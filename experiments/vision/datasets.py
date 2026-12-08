"""Load prepared image patches and standard torchvision datasets."""

from pathlib import Path

import numpy as np
from torch.utils.data import Subset


def _transpose_image(image):
    return image.transpose(-1, -2)


def _invert_image(image):
    return 1 - image


def load_patches(path, validation_fraction=0.2, blocks=100):
    """Use the final fraction of each contiguous block for held-out evaluation."""
    images = np.load(path, mmap_mode="r", allow_pickle=False)
    if images.ndim == 3:
        images = images[:, None]
    if images.ndim != 4 or len(images) < 2 or not 0 < validation_fraction < 1 or blocks < 1:
        raise ValueError("expected [N,C,H,W] patches and a positive split")
    # Keep an evaluation sample in each block, even on small inputs.
    blocks = min(
        blocks, max(1, int(len(images) * min(validation_fraction, 1 - validation_fraction)))
    )
    train, valid = [], []
    block_size = len(images) // blocks
    for i in range(blocks):
        start, end = i * block_size, (i + 1) * block_size if i < blocks - 1 else len(images)
        split = end - max(1, min(end - start - 1, round((end - start) * validation_fraction)))
        train.extend(range(start, split))
        valid.extend(range(split, end))
    return Subset(images, train), Subset(images, valid)


def load_natural(root, dataset):
    """Read van Hateren (vH) or Kyoto patches using the research data layout."""
    name, _, mode = dataset.partition("-")
    if not (name.startswith("vH") or name.startswith("Kyoto")):
        raise ValueError("expected a vH or Kyoto dataset")
    base = Path(root) / ("DOVES" if name.startswith("vH") else "Kyoto")
    if name == "vH":
        values = np.load(base / ("vh" + ("_" + mode if mode else "") + ".npy"), mmap_mode="r")
        if len(values) <= 80:
            raise ValueError("full van Hateren split requires more than 80 images")
        return values[:80], values[80:]
    if name == "Kyoto":
        # Portable numeric archive for the two image orientation groups.
        with np.load(
            base / "processed" / ("kyoto" + ("_" + mode if mode else "") + ".npz"),
            allow_pickle=False,
        ) as values:
            return values["(500,640)"], values["(640,500)"]
    if mode not in ("bw", "col", "wht"):
        raise ValueError("patch preprocessing must be bw, col or wht")
    filename = {"bw": "patches.npy", "col": "patches_color.npy", "wht": "processed.npy"}[mode]
    return load_patches(base / name / filename)


def load_standard(root, name, *, train=True, download=False):
    """Read torchvision's official split; downloads require an explicit opt-in."""
    from torchvision import datasets, transforms

    transform = transforms.ToTensor()
    common = dict(root=str(root), download=download, transform=transform)
    if name in ("MNIST", "FashionMNIST", "CIFAR10", "CIFAR100"):
        return getattr(datasets, name)(train=train, **common)
    if name == "EMNIST":
        common["transform"] = transforms.Compose([transform, _transpose_image])
        return datasets.EMNIST(split="letters", train=train, **common)
    if name == "Omniglot":
        common["transform"] = transforms.Compose(
            [
                transforms.Resize(28, interpolation=transforms.InterpolationMode.NEAREST),
                transform,
                _invert_image,
            ]
        )
        return datasets.Omniglot(background=train, **common)
    if name == "SVHN":
        return datasets.SVHN(split="train" if train else "test", **common)
    if name == "CelebA":
        return datasets.CelebA(split="train" if train else "test", **common)
    raise ValueError(f"unknown vision dataset {name!r}")
