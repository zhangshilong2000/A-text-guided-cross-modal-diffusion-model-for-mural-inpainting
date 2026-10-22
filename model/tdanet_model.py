
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import BaseModel
from . import network, base_function, external_function
from util import task, util
import itertools


class TDAnet(BaseModel):
    """Text-guided cross-modal diffusion model for mural inpainting."""

    def name(self):
        return "Text-Guided Cross-Modal Diffusion for Mural Inpainting"
    @staticmethod
    def modify_options(parser, is_train=True):
        parser.add_argument('--diffusion_steps', type=int, default=200,
                            help='number of diffusion time steps T')
        parser.add_argument('--beta_start', type=float, default=1e-4,
                            help='linear noise schedule beta start')
        parser.add_argument('--beta_end', type=float, default=0.02,
                            help='linear noise schedule beta end')
        parser.add_argument('--text_vocab_size', type=int, default=49408,
                            help='text vocabulary size')
        parser.add_argument('--text_max_len', type=int, default=32,
                            help='maximum text sequence length')
        parser.add_argument('--text_dim', type=int, default=512,
                            help='text embedding dimension')
        parser.add_argument('--text_heads', type=int, default=8,
                            help='number of text Transformer heads')
        parser.add_argument('--text_layers', type=int, default=6,
                            help='number of text Transformer layers')
        parser.add_argument('--ddim_steps', type=int, default=50,
                            help='DDIM sampling steps for inference')

        if is_train:
            parser.add_argument('--lambda_diffusion', type=float, default=1.0,
                                help='weight for noise prediction loss')
            parser.add_argument('--lambda_rec_l1', type=float, default=1.0,
                                help='weight for reconstruction consistency loss')
            parser.add_argument('--lambda_color', type=float, default=0.1,
                                help='weight for color moment loss')
        return parser

    def __init__(self, opt):
        BaseModel.__init__(self, opt)

        #  loss/visual/model names
        self.loss_names = ['diffusion', 'rcl', 'color']
        self.visual_names = ['img_m', 'img_truth', 'img_out']
        self.text_names = ['text_positive']
        self.model_names = ['TextEncoder', 'MaskControl', 'DiffusionUNet']

        self.T = opt.diffusion_steps
        self.ddim_steps = opt.ddim_steps

        # ---------------- Diffusion noise schedule (linear) ----------------
        betas = torch.linspace(opt.beta_start, opt.beta_end, self.T)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        # Register as buffers so they move with .to(device)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod',
                             torch.sqrt(1.0 - alphas_cumprod))
        # (1) Transformer text encoder  (Section 4.3)
        self.net_TextEncoder = network.TextEncoder(
            vocab_size=opt.text_vocab_size,
            max_len=opt.text_max_len,
            dim=opt.text_dim,
            heads=opt.text_heads,
            layers=opt.text_layers,
        )
        #  Multi-scale mask 
        self.net_MaskControl = network.MaskControlModule(
            out_channels=(64, 128, 256, 512)
        )
        #  U-Net diffusion backbone with per-layer cross-attention 
        self.net_DiffusionUNet = network.DiffusionUNet(
            in_channels=3,
            base_channels=64,
            text_dim=opt.text_dim,
        )

        if self.isTrain:
            self.L1loss = nn.L1Loss()
            self.MSEloss = nn.MSELoss()
            params = (
                list(self.net_TextEncoder.parameters()) +
                list(self.net_MaskControl.parameters()) +
                list(self.net_DiffusionUNet.parameters())
            )
            self.optimizer_G = torch.optim.Adam(
                params, lr=opt.lr, betas=(0.9, 0.999)
            )
            self.optimizers.append(self.optimizer_G)

        self.setup(opt)

    # input preparation
    def set_input(self, input, epoch=0):
        self.input = input
        self.image_paths = self.input['img_path']
        self.img = input['img']                    # range [0,1]
        self.mask = input['mask']                  # 1 = missing, 0 = intact
        self.caption_idx = input['caption_idx']
        self.caption_length = input['caption_len']

        if len(self.gpu_ids) > 0:
            self.img = self.img.cuda(self.gpu_ids[0], non_blocking=True)
            self.mask = self.mask.cuda(self.gpu_ids[0], non_blocking=True)

        # I_m (masked input) ¡ª see Eq.(1)  
        self.img_truth = self.img
        self.img_m = self.mask * self.img_truth

        # Text tokens: pad/truncate to max_len; build key-padding mask
        max_len = self.opt.text_max_len
        if self.caption_idx.size(1) > max_len:
            self.token_ids = self.caption_idx[:, :max_len]
        else:
            pad = max_len - self.caption_idx.size(1)
            self.token_ids = F.pad(self.caption_idx, (0, pad), value=0)

        # attention mask: True = padding (ignored)
        valid = torch.arange(max_len, device=self.token_ids.device)[None, :] \
                < self.caption_length[:, None].clamp(max=max_len)
        self.attn_mask = ~valid

        if len(self.gpu_ids) > 0:
            self.token_ids = self.token_ids.cuda(self.gpu_ids[0], non_blocking=True)
            self.attn_mask = self.attn_mask.cuda(self.gpu_ids[0], non_blocking=True)

    def q_sample(self, x0, t, noise):
        sqrt_a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
        sqrt_1ma = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
        return sqrt_a * x0 + sqrt_1ma * noise

    def forward(self):
        B = self.img_truth.size(0)

        # 1) sample t ~ Uniform{0, T-1}
        t = torch.randint(0, self.T, (B,), device=self.img_truth.device).long()

        # 2) noise & forward diffusion
        noise = torch.randn_like(self.img_truth)
        x_t = self.q_sample(self.img_truth, t, noise)

        # 3) text embedding & multi-scale mask features
        text_emb = self.net_TextEncoder(self.token_ids, self.attn_mask)
        mask_feats = self.net_MaskControl(self.mask)

        # 4) noise prediction
        noise_pred = self.net_DiffusionUNet(x_t, t, text_emb, mask_feats)

        # store
        self.t = t
        self.noise = noise
        self.noise_pred = noise_pred
        self.x_t = x_t
    def backward_G(self):
        # 1) Noise prediction loss (Eq. 11)
        self.loss_diffusion = self.MSEloss(self.noise_pred, self.noise) \
                              * self.opt.lambda_diffusion

        # 2) Reconstruction consistency loss (Eq. 12, approximated one-step)
        alpha_bar = self.alphas_cumprod[self.t].view(-1, 1, 1, 1)
        x0_pred = (self.x_t - torch.sqrt(1.0 - alpha_bar) * self.noise_pred) \
                  / torch.sqrt(alpha_bar)
        x0_pred = x0_pred.clamp(-1, 1)

        # compare with ground truth (x_0) as reconstruction consistency
        self.loss_rcl = self.L1loss(x0_pred, self.img_truth) \
                        * self.opt.lambda_rec_l1

        # 3) Color moment loss (Section 4.7.3): apply only on masked (inpainted) region
        self.loss_color = network.color_moment_loss(
            restored=x0_pred, target=self.img_truth, mask=self.mask
        ) * self.opt.lambda_color

        total = self.loss_diffusion + self.loss_rcl + self.loss_color
        total.backward()

    def optimize_parameters(self):
        self.forward()
        self.optimizer_G.zero_grad()
        self.backward_G()
        self.optimizer_G.step()

    # DDIM
    @torch.no_grad()
    def _ddim_step(self, x_t, t_cur, t_next, text_emb, mask_feats):
        t_tensor = torch.full((x_t.size(0),), t_cur, dtype=torch.long,
                              device=x_t.device)
        eps = self.net_DiffusionUNet(x_t, t_tensor, text_emb, mask_feats)

        alpha_t = self.alphas_cumprod[t_cur]
        alpha_next = self.alphas_cumprod[t_next] if t_next >= 0 \
                     else torch.tensor(1.0, device=x_t.device)

        x0_pred = (x_t - torch.sqrt(1 - alpha_t) * eps) / torch.sqrt(alpha_t)
        x0_pred = x0_pred.clamp(-1, 1)

        # DDIM (eta = 0) update
        x_next = torch.sqrt(alpha_next) * x0_pred \
                 + torch.sqrt(1 - alpha_next) * eps
        return x_next

    @torch.no_grad()
    def test(self, mark=None):
        self.save_results(self.img_truth, data_name='truth')
        self.save_results(self.img_m, data_name='mask')

        B = self.img_truth.size(0)

        # Text and mask features are constant across reverse steps
        text_emb = self.net_TextEncoder(self.token_ids, self.attn_mask)
        mask_feats = self.net_MaskControl(self.mask)

        # DDIM reverse trajectory
        x_t = torch.randn_like(self.img_truth)
        steps = torch.linspace(self.T - 1, 0, self.ddim_steps,
                               dtype=torch.long).tolist()
        for i, t_cur in enumerate(steps):
            t_next = steps[i + 1] if i + 1 < len(steps) else -1
            x_t = self._ddim_step(x_t, t_cur, t_next, text_emb, mask_feats)

        # Combine with intact pixels (Eq. 1)
        self.img_out = self.mask * self.img_truth + (1 - self.mask) * x_t
        self.save_results(self.img_out, data_name='out', mark=mark)