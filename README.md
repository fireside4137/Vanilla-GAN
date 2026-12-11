# Vanilla GAN on CelebA (PyTorch)

A from-scratch PyTorch implementation of a **Vanilla (MLP) Generative Adversarial Network (GAN)** trained on 64×64 aligned CelebA face images.

## Project Structure

```text
.
├── src/
│   ├── dataset.py        # ImageProcessor Dataset, CelebA transforms, DataLoader
│   └── models.py         # 4-layer MLP Generator & Discriminator
├── train.py              # CLI training script (saves samples & checkpoints)
├── vanilla_GAN.ipynb     # Interactive notebook walkthrough
├── requirements.txt
└── README.md
```

## Architecture

- **Generator:** 4-layer fully connected network mapping a 100-dim latent vector `z ~ N(0, 1)` to a `3 × 64 × 64` image:
  `100 → 256 → 512 → 1024 → 12,288` (`ReLU` hidden layers, `Tanh` output)
- **Discriminator:** 4-layer fully connected network classifying flattened `3 × 64 × 64` images as real or fake:
  `12,288 → 1024 → 512 → 256 → 1` (`LeakyReLU(0.2)` hidden layers, `Sigmoid` output)
- **Training:** `nn.BCELoss()` with `Adam(lr=0.0002, betas=(0.5, 0.999))`, `batch_size=128`, auto-selecting `mps`, `cuda`, or `cpu`.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Download the CelebA dataset:**
   Download `img_align_celeba` (e.g., from [Kaggle](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) or the official CelebA source) and place the extracted `img_align_celeba/` folder in the repository root.

## Usage

**Run via CLI:**
```bash
python train.py --data-dir ./img_align_celeba --epochs 5 --batch-size 128
```

Generated fixed-latent sample grids are saved to `outputs/epoch_<n>.png` and generator weights to `checkpoints/generator_epoch_<n>.pt`.

**Run interactively:**
Open `vanilla_GAN.ipynb` in Jupyter / VS Code and run all cells.

## Key Takeaway & Next Steps

A purely dense (MLP) Vanilla GAN has no spatial inductive bias, which limits its ability to generate sharp 64×64 facial details. A natural next step is replacing the dense layers with convolutional and transposed-convolutional layers (**DCGAN**).
