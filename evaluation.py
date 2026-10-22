import os
import glob
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity as ssim_fn
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage.filters import threshold_otsu

from dataloader.image_folder import make_dataset


parser = argparse.ArgumentParser(description='Evaluation on the mural test set')
parser.add_argument('--ground_truth_path', type=str,
                    default='eval_mural_diffusion.flist',
                    help='flist of ground-truth images produced by test.py')
parser.add_argument('--save_path', type=str,
                    default='results/mural_diffusion_test/',
                    help='directory containing *_out.png and *_truth.png')
parser.add_argument('--batch_test', type=int, default=50,
                    help='number of images per evaluation batch')
args = parser.parse_args()


def compute_psnr_ssim(gt, pred):
    """PSNR / SSIM on grayscale images in [0,1]."""
    gt_gray = rgb2gray(gt)
    pred_gray = rgb2gray(pred)
    psnr = psnr_fn(gt_gray, pred_gray, data_range=1.0)
    ssim = ssim_fn(gt_gray, pred_gray, data_range=1.0)
    return psnr, ssim


def edge_f1(gt, pred):
    """Canny-based edge F1-score (thresholds chosen by Otsu)."""
    gt_gray = (rgb2gray(gt) * 255).astype(np.uint8)
    pred_gray = (rgb2gray(pred) * 255).astype(np.uint8)
    try:
        t_gt = threshold_otsu(gt_gray)
        t_pred = threshold_otsu(pred_gray)
    except Exception:
        t_gt, t_pred = 100, 100
    e_gt = canny(gt_gray, low_threshold=t_gt * 0.5, high_threshold=t_gt)
    e_pred = canny(pred_gray, low_threshold=t_pred * 0.5, high_threshold=t_pred)

    tp = np.logical_and(e_gt, e_pred).sum()
    fp = np.logical_and(~e_gt, e_pred).sum()
    fn = np.logical_and(e_gt, ~e_pred).sum()
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    return f1


def bhattacharyya_hsv(gt, pred, bins_h=50, bins_s=60):
    """Bhattacharyya distance between HSV H/S histograms (lower is better)."""
    gt_hsv = np.asarray(Image.fromarray((gt * 255).astype(np.uint8)).convert('HSV'))
    pred_hsv = np.asarray(Image.fromarray((pred * 255).astype(np.uint8)).convert('HSV'))

    h_gt, _ = np.histogram(gt_hsv[..., 0], bins=bins_h, range=(0, 255), density=True)
    h_pred, _ = np.histogram(pred_hsv[..., 0], bins=bins_h, range=(0, 255), density=True)
    s_gt, _ = np.histogram(gt_hsv[..., 1], bins=bins_s, range=(0, 255), density=True)
    s_pred, _ = np.histogram(pred_hsv[..., 1], bins=bins_s, range=(0, 255), density=True)

    def bc(p, q):
        p = p / (p.sum() + 1e-8)
        q = q / (q.sum() + 1e-8)
        return np.sum(np.sqrt(p * q))

    bc_val = 0.5 * bc(h_gt, h_pred) + 0.5 * bc(s_gt, s_pred)
    return float(-np.log(bc_val + 1e-8))


def _try_lpips(device):
    """Return an LPIPS model if the package is available, else None."""
    try:
        import lpips
        model = lpips.LPIPS(net='alex').to(device).eval()
        return model
    except Exception:
        return None


def _try_fid():
    """Return a pytorch-fid FID object if available, else None."""
    try:
        from pytorch_fid.fid_score import calculate_fid_given_paths
        return calculate_fid_given_paths
    except Exception:
        return None


if __name__ == '__main__':
    gt_paths, gt_size = make_dataset(args.ground_truth_path)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lpips_model = _try_lpips(device)
    fid_fn = _try_fid()

    iters = int(np.ceil(gt_size / args.batch_test))

    metrics = {k: [] for k in ('psnr', 'ssim', 'lpips', 'edge_f1', 'bhatt')}
    out_paths_all = []

    for i in tqdm(range(iters)):
        start = i * args.batch_test
        end = min(start + args.batch_test, gt_size)
        for j in range(start, end):
            gt_path = gt_paths[j]
            gt_image = Image.open(gt_path).resize([256, 256]).convert('RGB')
            gt_np = np.asarray(gt_image).astype(np.float32) / 255.0

            prefix = os.path.basename(gt_path).split('truth')[0]
            out_candidates = sorted(glob.glob(os.path.join(args.save_path, prefix + 'out*.png')))
            if len(out_candidates) == 0:
                continue

            pred_path = out_candidates[0]
            out_paths_all.append(pred_path)

            pred_image = Image.open(pred_path).resize([256, 256]).convert('RGB')
            pred_np = np.asarray(pred_image).astype(np.float32) / 255.0

            psnr, ssim = compute_psnr_ssim(gt_np, pred_np)
            metrics['psnr'].append(psnr)
            metrics['ssim'].append(ssim)
            metrics['edge_f1'].append(edge_f1(gt_np, pred_np))
            metrics['bhatt'].append(bhattacharyya_hsv(gt_np, pred_np))

            if lpips_model is not None:
                gt_t = torch.from_numpy(gt_np).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
                pr_t = torch.from_numpy(pred_np).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
                with torch.no_grad():
                    metrics['lpips'].append(float(lpips_model(gt_t, pr_t).item()))

    if fid_fn is not None and len(out_paths_all) > 0:
        try:
            fid = fid_fn([os.path.dirname(p) for p in out_paths_all[:1]] * 2, 2048, device)
            metrics['fid'] = [float(fid)]
        except Exception:
            metrics['fid'] = []

    def _mean_ci(vals):
        if len(vals) == 0:
            return float('nan'), float('nan')
        arr = np.array(vals, dtype=np.float32)
        mean = float(arr.mean())
        ci = 1.96 * float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return mean, ci

    print('{:>10},{:>18},{:>10},{:>18},{:>10},{:>18}'.format(
        'PSNR', 'PSNR(mean¡ÀCI)', 'SSIM', 'SSIM(mean¡ÀCI)', 'EdgeF1', 'EdgeF1(mean¡ÀCI)'))
    p_m, p_ci = _mean_ci(metrics['psnr'])
    s_m, s_ci = _mean_ci(metrics['ssim'])
    e_m, e_ci = _mean_ci(metrics['edge_f1'])
    print('{:10.4f},{:>18},{:10.4f},{:>18},{:10.4f},{:>18}'.format(
        p_m, '¡À %.4f' % p_ci, s_m, '¡À %.4f' % s_ci, e_m, '¡À %.4f' % e_ci))

    if len(metrics['lpips']) > 0:
        l_m, l_ci = _mean_ci(metrics['lpips'])
        print('LPIPS: %.4f ¡À %.4f' % (l_m, l_ci))
    if len(metrics.get('fid', [])) > 0:
        print('FID: %.4f' % metrics['fid'][0])
    b_m, b_ci = _mean_ci(metrics['bhatt'])
    print('Bhattacharyya distance: %.4f ¡À %.4f' % (b_m, b_ci))