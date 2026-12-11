import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision

from src.dataset import get_dataloader
from src.models import Discriminator, Generator


def get_device():
    """Select the best available device: MPS, CUDA, or CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_generated_images(generator, epoch, device, z_dim=100, fixed_z=None, output_dir="outputs", show=False):
    """Generate and save a grid of sample images for the given epoch."""
    os.makedirs(output_dir, exist_ok=True)
    generator.eval()
    with torch.no_grad():
        z = fixed_z if fixed_z is not None else torch.randn(8, z_dim, device=device)
        generated_imgs = generator(z).detach().cpu()
    generator.train()

    grid = torchvision.utils.make_grid(generated_imgs, nrow=4, normalize=True)
    plt.figure(figsize=(8, 4))
    plt.imshow(np.transpose(grid, (1, 2, 0)))
    plt.title(f"epoch {epoch + 1}")
    plt.axis("off")
    plt.savefig(os.path.join(output_dir, f"epoch_{epoch + 1}.png"), bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


def train(
    generator,
    discriminator,
    dataloader,
    g_optimizer,
    d_optimizer,
    criterion,
    device,
    z_dim=100,
    epochs=5,
    output_dir="outputs",
    checkpoint_dir="checkpoints",
    show=False,
):
    """Run the adversarial training loop and return (g_losses, d_losses)."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    fixed_z = torch.randn(8, z_dim, device=device)
    g_losses, d_losses = [], []

    for epoch in range(epochs):
        for i, imgs in enumerate(dataloader):
            real_imgs = imgs.to(device)
            batch_size = real_imgs.size(0)

            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # Train Discriminator
            d_optimizer.zero_grad()
            fake_imgs = generator(torch.randn(batch_size, z_dim, device=device))
            real_loss = criterion(discriminator(real_imgs), real_labels)
            fake_loss = criterion(discriminator(fake_imgs.detach()), fake_labels)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            d_optimizer.step()

            # Train Generator
            g_optimizer.zero_grad()
            g_loss = criterion(discriminator(fake_imgs), real_labels)
            g_loss.backward()
            g_optimizer.step()

            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())

            if i % 50 == 0:
                print(
                    f"epoch: {epoch + 1}/{epochs} | batch: {i + 1} | "
                    f"G-loss: {g_loss.item():.4f} | D-loss: {d_loss.item():.4f}"
                )

        save_generated_images(
            generator, epoch, device, z_dim=z_dim, fixed_z=fixed_z, output_dir=output_dir, show=show
        )
        torch.save(generator.state_dict(), os.path.join(checkpoint_dir, f"generator_epoch_{epoch + 1}.pt"))

    return g_losses, d_losses


def parse_args():
    parser = argparse.ArgumentParser(description="Train a Vanilla GAN on CelebA.")
    parser.add_argument("--data-dir", type=str, default="./img_align_celeba")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--z-dim", type=int, default=100)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_device()
    print(f"Using device: {device}")

    dataloader = get_dataloader(args.data_dir, batch_size=args.batch_size)
    print(f"Loaded {len(dataloader.dataset)} images")

    generator = Generator(z_dim=args.z_dim).to(device)
    discriminator = Discriminator().to(device)

    criterion = nn.BCELoss()
    g_optimizer = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    train(
        generator=generator,
        discriminator=discriminator,
        dataloader=dataloader,
        g_optimizer=g_optimizer,
        d_optimizer=d_optimizer,
        criterion=criterion,
        device=device,
        z_dim=args.z_dim,
        epochs=args.epochs,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
    )


if __name__ == "__main__":
    main()
