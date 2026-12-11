# Vanilla GAN on CelebA (PyTorch)

A from-scratch PyTorch implementation of a **Vanilla (MLP) Generative Adversarial Network (GAN)** trained on 64×64 aligned CelebA face images.

## Overview

- **Notebook:** [`vanilla_GAN.ipynb`](vanilla_GAN.ipynb)
- **Dataset:** CelebA (`img_align_celeba`, 200k+ face images, center-cropped to 178×178 and resized to 64×64 RGB, normalized to `[-1, 1]`)
- **Hardware Support:** Automatically uses Apple Silicon (`mps`), NVIDIA (`cuda`), or `cpu`.

## Architecture

- **Generator:** 4-layer fully connected network mapping a 100-dim latent vector `z ~ N(0, 1)` to a `3 × 64 × 64` image:
  `100 → 256 → 512 → 1024 → 12,288` (`ReLU` hidden layers, `Tanh` output)
- **Discriminator:** 4-layer fully connected network classifying flattened `3 × 64 × 64` images as real or fake:
  `12,288 → 1024 → 512 → 256 → 1` (`LeakyReLU(0.2)` hidden layers, `Sigmoid` output)
- **Training:** `nn.BCELoss()` with `Adam(lr=0.0002, betas=(0.5, 0.999))`, `batch_size=128`, saving fixed-latent sample grids per epoch to `outputs/`.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the CelebA dataset:**
   Download `img_align_celeba` (e.g., from [Kaggle](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) or the official CelebA source) and place the extracted `img_align_celeba/` folder in the repository root:
   ```text
   .
   ├── img_align_celeba/
   │   ├── 000001.jpg
   │   └── ...
   ├── vanilla_GAN.ipynb
   ├── requirements.txt
   └── README.md
   ```

3. **Run the notebook:**
   Open `vanilla_GAN.ipynb` in Jupyter / VS Code and run all cells. Generated sample grids are saved to `outputs/epoch_<n>.png`.

## Key Takeaway & Next Steps

A purely dense (MLP) Vanilla GAN has no spatial inductive bias, which limits its ability to generate sharp 64×64 facial details. A natural next step is replacing the dense layers with convolutional and transposed-convolutional layers (**DCGAN**).
