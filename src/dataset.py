import os
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png")


class ImageProcessor(Dataset):
    """Dataset that loads RGB images from a directory and applies transforms."""

    def __init__(self, root_dir_path, transformations=None):
        self.root_dir_path = root_dir_path
        self.transformations = transformations
        self.all_img_paths = sorted(
            os.path.join(root_dir_path, img)
            for img in os.listdir(root_dir_path)
            if img.lower().endswith(VALID_EXTENSIONS)
        )

    def __len__(self):
        return len(self.all_img_paths)

    def __getitem__(self, idx):
        img_path = self.all_img_paths[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transformations:
            img = self.transformations(img)
        return img


def get_celeba_transforms(img_size=64):
    """Return standard CelebA center-crop, resize, and [-1, 1] normalization."""
    return transforms.Compose([
        transforms.CenterCrop(178),
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])


def get_dataloader(root_dir_path, batch_size=128, img_size=64, shuffle=True, num_workers=0):
    """Build a DataLoader for CelebA images."""
    dataset = ImageProcessor(root_dir_path, transformations=get_celeba_transforms(img_size))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
