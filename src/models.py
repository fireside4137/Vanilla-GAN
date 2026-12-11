import torch.nn as nn


class Generator(nn.Module):
    """4-layer MLP Generator mapping latent vector z to an RGB image."""

    def __init__(self, z_dim=100, img_channels=3, img_size=64):
        super().__init__()
        self.z_dim = z_dim
        self.img_channels = img_channels
        self.img_size = img_size

        self.model = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, img_size * img_size * img_channels),
            nn.Tanh(),
        )

    def forward(self, z):
        img = self.model(z)
        return img.view(img.size(0), self.img_channels, self.img_size, self.img_size)


class Discriminator(nn.Module):
    """4-layer MLP Discriminator classifying flattened images as real or fake."""

    def __init__(self, img_channels=3, img_size=64):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(img_channels * img_size * img_size, 1024),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, img):
        return self.model(img)
