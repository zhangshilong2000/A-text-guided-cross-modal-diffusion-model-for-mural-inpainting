# network.py
# =============================================================================
# Text-Guided Cross-Modal Diffusion Model for Mural Inpainting
# =============================================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F



class TimeEmbedding(nn.Module):
    """Sinusoidal time-step embedding followed by MLP."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim * 4),
        )

    def forward(self, t):
        device = t.device
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time_mlp(t_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)

class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim, heads=8, dim_head=64):
        super().__init__()
        inner_dim = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, query_dim)

        self.norm = nn.GroupNorm(8, query_dim)

    def forward(self, x, context):
        # x: (B, C, H, W) -> (B, H*W, C)
        B, C, H, W = x.shape
        x_norm = self.norm(x)
        q = x_norm.flatten(2).transpose(1, 2)  # (B, N, C)
        k = context  # (B, L, context_dim)
        v = context

        q = self.to_q(q)
        k = self.to_k(k)
        v = self.to_v(v)

        # reshape for multi-head
        q = q.view(B, -1, self.heads, self.dim_head).transpose(1, 2)  # (B, heads, N, d)
        k = k.view(B, -1, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(B, -1, self.heads, self.dim_head).transpose(1, 2)

        attn = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dim_head), dim=-1)
        out = attn @ v  # (B, heads, N, d)
        out = out.transpose(1, 2).reshape(B, H * W, self.heads * self.dim_head)
        out = self.to_out(out)
        out = out.transpose(1, 2).view(B, C, H, W)
        return x + out  # residual



class TextEncoder(nn.Module):
    """6-layer Transformer encoder, embedding dim 512, 8 heads, max length 32."""
    def __init__(self, vocab_size=49408, max_len=32, dim=512, heads=8, layers=6):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.norm = nn.LayerNorm(dim)

    def forward(self, token_ids, attention_mask=None):
        x = self.token_emb(token_ids) + self.pos_emb[:, : token_ids.size(1)]
        x = self.transformer(x, src_key_padding_mask=attention_mask)
        return self.norm(x)  # (B, L, dim)


class MaskControlModule(nn.Module):
    """
    Pixel unshuffle + feature extraction at 4 scales.
    Each scale: 1 conv + 2 residual blocks (no time embedding).
    Outputs mask features at 4 scales matching U-Net decoder resolutions.
    """
    def __init__(self, out_channels=(64, 128, 256, 512)):
        super().__init__()
        self.out_channels = out_channels
        self.unshuffle = nn.PixelUnshuffle(2)

        self.stem = nn.Sequential(
            nn.Conv2d(4 * 3, out_channels[0], 3, padding=1),
            nn.SiLU(),
        )
        self.scale_blocks = nn.ModuleList()
        in_ch = out_channels[0]
        for i, oc in enumerate(out_channels):
            blocks = nn.Sequential(
                nn.Conv2d(in_ch, oc, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(oc, oc, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(oc, oc, 3, padding=1),
            )
            self.scale_blocks.append(blocks)
            in_ch = oc
        self.downsample = nn.ModuleList([
            nn.Conv2d(out_channels[i], out_channels[i + 1], 3, stride=2, padding=1)
            for i in range(len(out_channels) - 1)
        ])

    def forward(self, mask):
        # mask: (B, 1, H, W) -> repeat to 3 channels
        if mask.shape[1] == 1:
            mask = mask.repeat(1, 3, 1, 1)
        x = self.unshuffle(mask)  # (B, 12, H/2, W/2)
        x = self.stem(x)
        feats = []
        for i, block in enumerate(self.scale_blocks):
            x = block(x)
            feats.append(x)
            if i < len(self.downsample):
                x = self.downsample[i](x)
        return feats  # list of 4 feature maps, low-to-high resolution


class DiffusionUNet(nn.Module):
    def __init__(
        self,
        in_channels=3,
        base_channels=64,
        channel_mults=(1, 2, 4, 8),   # 64, 128, 256, 512
        text_dim=512,
        time_dim=256,
        num_heads=8,
        num_res_blocks=2,
    ):
        super().__init__()
        self.time_embed = nn.Sequential(
            TimeEmbedding(base_channels),
            nn.Linear(base_channels * 4, time_dim),
        )

        # initial conv
        self.init_conv = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        # ----- encoder -----
        self.enc_blocks = nn.ModuleList()
        self.enc_attn = nn.ModuleList()
        self.enc_down = nn.ModuleList()
        ch = base_channels
        enc_channels = []
        for i, mult in enumerate(channel_mults):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks):
                self.enc_blocks.append(ResBlock(ch, out_ch, time_dim))
                self.enc_attn.append(CrossAttention(out_ch, text_dim, heads=num_heads))
                ch = out_ch
                enc_channels.append(ch)
            if i < len(channel_mults) - 1:
                self.enc_down.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1))

        # ----- bottleneck (2 layers) -----
        self.mid_block1 = ResBlock(ch, ch, time_dim)
        self.mid_attn1 = CrossAttention(ch, text_dim, heads=num_heads)
        self.mid_block2 = ResBlock(ch, ch, time_dim)
        self.mid_attn2 = CrossAttention(ch, text_dim, heads=num_heads)

        # ----- decoder -----
        self.dec_blocks = nn.ModuleList()
        self.dec_attn = nn.ModuleList()
        self.dec_up = nn.ModuleList()
        self.mask_proj = nn.ModuleList()
        for i, mult in reversed(list(enumerate(channel_mults))):
            out_ch = base_channels * mult
            for _ in range(num_res_blocks + 1):
                self.dec_blocks.append(ResBlock(ch + out_ch, out_ch, time_dim))
                self.dec_attn.append(CrossAttention(out_ch, text_dim, heads=num_heads))
                self.mask_proj.append(nn.Conv2d(out_ch, out_ch, 1))
                ch = out_ch
            if i > 0:
                self.dec_up.append(nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1))

        # output
        self.out_norm = nn.GroupNorm(8, ch)
        self.out_conv = nn.Conv2d(ch, in_channels, 3, padding=1)

    def forward(self, x, t, text_emb, mask_feats):
        """
        x: (B, 3, H, W) noisy image
        t: (B,) time step
        text_emb: (B, L, text_dim)
        mask_feats: list of 4 tensors from MaskControlModule
        """
        t_emb = self.time_embed(t)
        h = self.init_conv(x)
        skips = []

        # encoder
        idx = 0
        for i, (block, attn) in enumerate(zip(self.enc_blocks, self.enc_attn)):
            h = block(h, t_emb)
            h = attn(h, text_emb)
            skips.append(h)
            if (i + 1) % 2 == 0 and i < len(self.enc_blocks) - 1:
                h = self.enc_down[i // 2](h)

        # bottleneck
        h = self.mid_block1(h, t_emb)
        h = self.mid_attn1(h, text_emb)
        h = self.mid_block2(h, t_emb)
        h = self.mid_attn2(h, text_emb)

        # decoder (reverse skips)
        skips = skips[::-1]
        mask_feats = mask_feats[::-1]
        up_idx = 0
        for i, (block, attn, mproj) in enumerate(zip(self.dec_blocks, self.dec_attn, self.mask_proj)):
            skip = skips[i]
            h = torch.cat([h, skip], dim=1)
            h = block(h, t_emb)
          
            mf = mask_feats[min(i // 3, len(mask_feats) - 1)]
            if mf.shape[-2:] != h.shape[-2:]:
                mf = F.interpolate(mf, size=h.shape[-2:], mode="bilinear", align_corners=False)
            h = h + mproj(mf)
            h = attn(h, text_emb)
            if (i + 1) % 3 == 0 and up_idx < len(self.dec_up):
                h = self.dec_up[up_idx](h)
                up_idx += 1

        h = self.out_conv(F.silu(self.out_norm(h)))
        return h


class TextGuidedCrossModalDiffusion(nn.Module):
    def __init__(
        self,
        image_size=256,
        in_channels=3,
        base_channels=64,
        text_vocab_size=49408,
        text_max_len=32,
        text_dim=512,
        text_heads=8,
        text_layers=6,
    ):
        super().__init__()
        self.text_encoder = TextEncoder(
            vocab_size=text_vocab_size,
            max_len=text_max_len,
            dim=text_dim,
            heads=text_heads,
            layers=text_layers,
        )
        self.mask_control = MaskControlModule(out_channels=(64, 128, 256, 512))
        self.unet = DiffusionUNet(
            in_channels=in_channels,
            base_channels=base_channels,
            text_dim=text_dim,
        )

    def forward(self, x_t, t, token_ids, attention_mask, mask):
        text_emb = self.text_encoder(token_ids, attention_mask)
        mask_feats = self.mask_control(mask)
        noise_pred = self.unet(x_t, t, text_emb, mask_feats)
        return noise_pred



def diffusion_loss(noise_pred, noise, mask=None):
    """Noise prediction loss (L2)."""
    if mask is not None:
        loss = F.mse_loss(noise_pred * mask, noise * mask, reduction="sum") / (mask.sum() + 1e-8)
    else:
        loss = F.mse_loss(noise_pred, noise)
    return loss


def reconstruction_consistency_loss(x_t_minus_1, x_hat_t_minus_1):
    """L_RCL: reconstruction consistency between adjacent steps."""
    return F.l1_loss(x_hat_t_minus_1, x_t_minus_1)


def color_moment_loss(restored, target, mask):
    """
    L_color: align first- and second-order color moments (mean, std)
    in RGB and HSV spaces over the masked (inpainted) region.
    """
    # RGB moments
    def moments(img):
        mu = img.mean(dim=(2, 3))
        std = img.std(dim=(2, 3)) + 1e-8
        return mu, std

    mu_r, std_r = moments(restored)
    mu_t, std_t = moments(target)
    loss_rgb = F.mse_loss(mu_r, mu_t) + F.mse_loss(std_r, std_t)

    # HSV moments (convert via differentiable approximation or use kornia if available)
    try:
        import kornia
        hsv_r = kornia.color.rgb_to_hsv(restored.clamp(0, 1))
        hsv_t = kornia.color.rgb_to_hsv(target.clamp(0, 1))
        # only H and S channels
        mu_hr, std_hr = moments(hsv_r[:, :2])
        mu_ht, std_ht = moments(hsv_t[:, :2])
        loss_hsv = F.mse_loss(mu_hr, mu_ht) + F.mse_loss(std_hr, std_ht)
    except ImportError:
        loss_hsv = 0.0

    return loss_rgb + loss_hsv