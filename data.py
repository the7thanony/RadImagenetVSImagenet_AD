from __future__ import annotations

import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .settings import DatasetSpec, IMAGENET_MEAN, IMAGENET_STD


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def mixup_data(x, y, alpha=0.2, device="cuda"):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def cutmix_data(x, y, alpha=1.0, device="cuda"):
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(device)

    width, height = x.size(2), x.size(3)
    cut_ratio = np.sqrt(1.0 - lam)
    cut_width = int(width * cut_ratio)
    cut_height = int(height * cut_ratio)

    center_x = np.random.randint(width)
    center_y = np.random.randint(height)

    x1 = np.clip(center_x - cut_width // 2, 0, width)
    y1 = np.clip(center_y - cut_height // 2, 0, height)
    x2 = np.clip(center_x + cut_width // 2, 0, width)
    y2 = np.clip(center_y + cut_height // 2, 0, height)

    mixed_x = x.clone()
    mixed_x[:, :, x1:x2, y1:y2] = x[index, :, x1:x2, y1:y2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (width * height))
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def get_train_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size + 20, image_size + 20)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_test_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_tta_transforms(image_size: int):
    return [
        transforms.Compose(
            [
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        transforms.Compose(
            [
                transforms.Resize((image_size + 20, image_size + 20)),
                transforms.RandomRotation(degrees=(5, 5)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
        transforms.Compose(
            [
                transforms.Resize((image_size + 20, image_size + 20)),
                transforms.RandomRotation(degrees=(-5, -5)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        ),
    ]


class ImageSamplesDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def get_labels(self):
        return [label for _, label in self.samples]

    def class_counts(self):
        return Counter(self.get_labels())


def collect_samples(root_dir: Path | str, class_names):
    root_dir = Path(root_dir)
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
    samples = []
    for cls in class_names:
        cls_dir = root_dir / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Expected folder '{cls_dir}' not found.")
        for file_name in os.listdir(cls_dir):
            if Path(file_name).suffix.lower() in VALID_EXTS:
                samples.append((str(cls_dir / file_name), class_to_idx[cls]))
    if not samples:
        raise RuntimeError(f"No images found in {root_dir}")
    return samples


def stratified_split(samples, test_ratio=0.2, seed=42):
    by_class = {}
    for path, label in samples:
        by_class.setdefault(label, []).append((path, label))

    rnd = random.Random(seed)
    train, test = [], []
    for label, group in by_class.items():
        rnd.shuffle(group)
        n_test = max(1, int(round(len(group) * test_ratio)))
        test.extend(group[:n_test])
        train.extend(group[n_test:])
    rnd.shuffle(train)
    rnd.shuffle(test)
    return train, test


def compute_class_weights(dataset, num_classes, device):
    counts = dataset.class_counts()
    total = len(dataset)
    weights = []
    for cls_idx in range(num_classes):
        count = counts.get(cls_idx, 1)
        weights.append(total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def get_weighted_sampler(dataset):
    labels = dataset.get_labels()
    counts = Counter(labels)
    total = len(labels)
    weights_per_class = {cls: total / count for cls, count in counts.items()}
    sample_weights = [weights_per_class[label] for label in labels]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def build_dataloaders(spec: DatasetSpec, batch_size: int, num_workers: int, seed: int):
    if spec.train_dir is not None and spec.test_dir is not None:
        train_samples = collect_samples(spec.train_dir, spec.class_names)
        test_samples = collect_samples(spec.test_dir, spec.class_names)
    elif spec.root_dir is not None:
        samples = collect_samples(spec.root_dir, spec.class_names)
        train_samples, test_samples = stratified_split(samples, test_ratio=spec.test_ratio, seed=seed)
    else:
        raise ValueError(f"DatasetSpec '{spec.name}' must define either train/test dirs or a root dir.")

    train_ds = ImageSamplesDataset(train_samples, transform=get_train_transform(spec.image_size))
    test_ds = ImageSamplesDataset(test_samples, transform=get_test_transform(spec.image_size))

    print(f"\n  Train samples: {len(train_ds)}")
    print(f"  Test  samples: {len(test_ds)}")
    print("  Train class distribution:")
    counts = train_ds.class_counts()
    for idx, cls in enumerate(spec.class_names):
        print(f"    [{idx}] {cls}: {counts.get(idx, 0)}")

    if spec.use_sampler:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=get_weighted_sampler(train_ds),
            num_workers=num_workers,
            pin_memory=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
        )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader, train_ds, test_ds
