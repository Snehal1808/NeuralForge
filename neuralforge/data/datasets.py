
from torchvision import datasets
from torch.utils.data import DataLoader, Subset
import numpy as np
from .augmentations import self_supervised_transform, eval_transform, supervised_transform

DATASETS = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100, "stl10": datasets.STL10}

def make_dataset(name, root="./data", split="train", transform=None, download=True):
    name = name.lower()
    if name not in DATASETS:
        raise ValueError(f"Unsupported dataset: {name}")
    cls = DATASETS[name]
    if name == "stl10":
        stl_split = "unlabeled" if split == "unlabeled" else ("train" if split == "train" else "test")
        return cls(root=root, split=stl_split, transform=transform, download=download)
    train = split == "train"
    return cls(root=root, train=train, transform=transform, download=download)

def make_ssl_dataset(name="cifar10", root="./data", image_size=32):
    return make_dataset(name, root, "unlabeled" if name == "stl10" else "train",
                        self_supervised_transform(image_size))

def make_eval_dataset(name="cifar10", root="./data", train=True, image_size=32):
    return make_dataset(name, root, "train" if train else "test",
                        eval_transform(image_size))

def make_supervised_dataset(name="cifar10", root="./data", train=True, image_size=32):
    return make_dataset(name, root, "train" if train else "test",
                        supervised_transform(image_size, train=train))

def make_loader(dataset, batch_size=128, shuffle=True, num_workers=2, drop_last=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True,
                      drop_last=drop_last, persistent_workers=num_workers > 0)

def subset_indices(n, fraction, seed=42):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1].")
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return idx[:max(1, int(round(n * fraction)))]

def class_count(name):
    return 100 if name.lower() == "cifar100" else 10
