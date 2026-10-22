# Fr¨¦chet Inception Distance (FID) for Mural Inpainting Evaluation


FID measures the distance between the Inception feature distributions of real mural
images and inpainted results. It is used together with PSNR, SSIM, LPIPS, Edge F1-score,
and Bhattacharyya distance to evaluate the proposed model and the baselines.

The implementation is a PyTorch port of the official TensorFlow FID
([bioinf-jku/TTUR](https://github.com/bioinf-jku/TTUR)), with the FID-specific
InceptionV3 weights (`pt_inception-2015-12-05-6726825d.pth`) so that the reported
scores are numerically comparable to the ones in the paper.

---

## Files

| File | Purpose |
| --- | --- |
| `inception.py` | InceptionV3 with FID-specific weights and patched blocks (InceptionA/C/E) |
| `fid_score.py` | FID computation script adapted for the mural test directory layout |

Both files assume PyTorch ¡Ý 1.2 and torchvision ¡Ý 0.6. The code has been tested with
PyTorch 2.1, torchvision 0.16, CUDA 11.8, and a single NVIDIA RTX A5000.

## Usage inside this project

`test.py` writes `*_truth.png` and `*_out.png` into `results_dir`. The FID can be computed
either on that single directory or on two separate directories.

**Single directory** (paired truth/out files, as produced by `test.py`):

```bash
python fid_score.py --path results/mural_diffusion_test --gpu 0