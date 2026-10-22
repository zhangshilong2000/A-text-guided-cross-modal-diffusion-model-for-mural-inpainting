
# Text-Guided Cross-Modal Diffusion for Mural Inpainting

This repository implements a text-guided cross-modal diffusion model for ancient mural inpainting.
Given a damaged mural image, a mask, and a textual description, the model reconstructs the missing region with both semantic consistency and structural continuity.

The framework consists of three components:

- **Diffusion inpainting backbone** ！ a U-Net with 4 encoder stages, 2 bottleneck layers, and 4 decoder stages.
- **Text guidance module** ！ a Transformer text encoder (6 layers, 8 heads, 512-dim) with token-level
  cross-attention inserted at every U-Net level.
- **Mask control module** ！ a pixel-unshuffle + multi-scale residual network that injects mask features
  into each decoder stage.

Training uses three losses: noise prediction loss, reconstruction consistency loss, and a color moment
loss (weighted 1.0 : 1.0 : 0.1). Inference uses DDIM sampling with 50 steps by default.

---

## Getting started

### Installation

Tested with Ubuntu 24.04, Python 3.8, PyTorch 2.1, CUDA 11.8, and a single NVIDIA RTX A5000 (24 GB).

```bash
pip install torch torchvision
pip install transformers kornia lpips pytorch-fid
pip install scikit-image nltk tqdm visdom dominate

# Text-Guided Cross-Modal Diffusion for Mural Inpainting

This repository implements a text-guided cross-modal diffusion model for ancient mural inpainting.
Given a damaged mural image, a mask, and a textual description, the model reconstructs the missing
region with both semantic consistency and structural continuity.

The framework consists of three components:

- **Diffusion inpainting backbone** ！ a U-Net with 4 encoder stages, 2 bottleneck layers, and 4 decoder stages.
- **Text guidance module** ！ a Transformer text encoder (6 layers, 8 heads, 512-dim) with token-level
  cross-attention inserted at every U-Net level.
- **Mask control module** ！ a pixel-unshuffle + multi-scale residual network that injects mask features
  into each decoder stage.

Training uses three losses: noise prediction loss, reconstruction consistency loss, and a color moment
loss (weighted 1.0 : 1.0 : 0.1). Inference uses DDIM sampling with 50 steps by default.

---

## Getting started

### Installation

Tested with Ubuntu 24.04, Python 3.8, PyTorch 2.1, CUDA 11.8, and a single NVIDIA RTX A5000 (24 GB).

```bash
pip install torch torchvision
pip install transformers kornia lpips pytorch-fid
pip install scikit-image nltk tqdm visdom dominate

{
  "mural_0001.png": "The deer has an ochre-red body with a white neck and belly.",
  "mural_0002.png": "The Buddha has black hair, firm eyes, and red lips."
}

@article{mural_diffusion,
  title   = {A Text-Guided Cross-Modal Diffusion Model for Mural Inpainting},
  journal = {Engineering Applications of Artificial Intelligence},
  year    = {2026}
}