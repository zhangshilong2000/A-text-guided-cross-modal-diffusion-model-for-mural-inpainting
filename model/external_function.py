import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Diffusion schedule & sampling utilities
# ---------------------------------------------------------------------------
def make_beta_schedule(schedule='linear', n_timesteps=200, start=1e-4, end=0.02):
    """Return a 1-D tensor of beta values for the forward diffusion process."""
    if schedule == 'linear':
        return torch.linspace(start, end, n_timesteps)
    elif schedule == 'cosine':
        steps = n_timesteps + 1
        s = 0.008
        t = torch.linspace(0, n_timesteps, steps) / n_timesteps + s
        alphas_cumprod = torch.cos(t / (1 + s) * torch.pi / 2) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    else:
        raise NotImplementedError(f'Unknown schedule: {schedule}')


def extract(a, t, x_shape):
    """Gather values from 1-D tensor `a` by index `t` and reshape for broadcasting."""
    b = t.shape[0]
    out = a.gather(-1, t.to(a.device))
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


def q_sample(x_start, t, noise, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod):
    """Forward diffusion: q(x_t | x_0)."""
    sqrt_a = extract(sqrt_alphas_cumprod, t, x_start.shape)
    sqrt_1ma = extract(sqrt_one_minus_alphas_cumprod, t, x_start.shape)
    return sqrt_a * x_start + sqrt_1ma * noise


@torch.no_grad()
def ddim_sample(model, x_t, text_emb, mask_feats, alphas_cumprod,
                num_steps=50, eta=0.0):
    """
    DDIM reverse sampling.
    `model` must accept (x_t, t, text_emb, mask_feats) and return predicted noise.
    """
    T = alphas_cumprod.numel()
    steps = torch.linspace(T - 1, 0, num_steps, dtype=torch.long, device=x_t.device)
    for i, t_cur in enumerate(steps):
        t_next = steps[i + 1] if i + 1 < len(steps) else torch.tensor(-1, device=x_t.device)
        t_batch = torch.full((x_t.size(0),), t_cur, dtype=torch.long, device=x_t.device)
        eps = model(x_t, t_batch, text_emb, mask_feats)

        alpha_t = alphas_cumprod[t_cur]
        alpha_next = alphas_cumprod[t_next] if t_next >= 0 else torch.tensor(1.0, device=x_t.device)

        x0_pred = (x_t - torch.sqrt(1 - alpha_t) * eps) / torch.sqrt(alpha_t)
        x0_pred = x0_pred.clamp(-1, 1)

        sigma = eta * torch.sqrt((1 - alpha_next) / (1 - alpha_t) * (1 - alpha_t / alpha_next))
        noise = torch.randn_like(x_t) if eta > 0 else 0.0
        x_t = torch.sqrt(alpha_next) * x0_pred \
              + torch.sqrt(1 - alpha_next - sigma ** 2) * eps \
              + sigma * noise
    return x_t


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------
def ContentLoss(input, target):
    target = target.detach()
    return F.l1_loss(input, target)


def GramMatrix(input):
    s = input.size()
    features = input.view(s[0], s[1], s[2] * s[3])
    features_t = torch.transpose(features, 1, 2)
    return torch.bmm(features, features_t).div(s[1] * s[2] * s[3])


def StyleLoss(input, target):
    target = GramMatrix(target).detach()
    input = GramMatrix(input)
    return F.l1_loss(input, target)


def color_moment_loss(restored, target, mask=None):
    """
    Color moment loss over the inpainted region.
    Aligns mean and standard deviation in RGB and HSV spaces.
    """
    def _moments(img):
        mu = img.mean(dim=(2, 3))
        std = img.std(dim=(2, 3)) + 1e-8
        return mu, std

    mu_r, std_r = _moments(restored)
    mu_t, std_t = _moments(target)
    loss_rgb = F.mse_loss(mu_r, mu_t) + F.mse_loss(std_r, std_t)

    try:
        import kornia
        hsv_r = kornia.color.rgb_to_hsv(restored.clamp(0, 1))
        hsv_t = kornia.color.rgb_to_hsv(target.clamp(0, 1))
        mu_hr, std_hr = _moments(hsv_r[:, :2])
        mu_ht, std_ht = _moments(hsv_t[:, :2])
        loss_hsv = F.mse_loss(mu_hr, mu_ht) + F.mse_loss(std_hr, std_ht)
    except ImportError:
        loss_hsv = 0.0

    return loss_rgb + loss_hsv


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------
@torch.no_grad()
def compute_psnr(pred, target, max_val=1.0):
    mse = F.mse_loss(pred, target, reduction='none').view(pred.size(0), -1).mean(dim=1)
    psnr = 10 * torch.log10((max_val ** 2) / (mse + 1e-8))
    return psnr.mean().item()


@torch.no_grad()
def compute_ssim(pred, target, window_size=11, max_val=1.0):
    """Single-scale SSIM (uniform window)."""
    C1 = (0.01 * max_val) ** 2
    C2 = (0.03 * max_val) ** 2
    mu_x = F.avg_pool2d(pred, window_size, 1, window_size // 2)
    mu_y = F.avg_pool2d(target, window_size, 1, window_size // 2)
    sigma_x = F.avg_pool2d(pred * pred, window_size, 1, window_size // 2) - mu_x ** 2
    sigma_y = F.avg_pool2d(target * target, window_size, 1, window_size // 2) - mu_y ** 2
    sigma_xy = F.avg_pool2d(pred * target, window_size, 1, window_size // 2) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)) / \
               ((mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2))
    return ssim_map.mean().item()


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------
def img_crop(input, size=224):
    return F.interpolate(input, size=(size, size), mode='bilinear', align_corners=True)


class Normalization(nn.Module):
    def __init__(self, mean, std):
        super(Normalization, self).__init__()
        self.mean = mean.view(-1, 1, 1)
        self.std = std.view(-1, 1, 1)

    def forward(self, input):
        return (input - self.mean) / self.std