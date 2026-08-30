"""
data_utils.py
--------------
Generic dataset loading + splitting across simulated hospitals.

Works with ANY image classification dataset laid out in the standard
torchvision ImageFolder format:

    data/
      class_1/  img1.jpg  img2.jpg  ...
      class_2/  img1.jpg  img2.jpg  ...
      ...

No dataset is bundled with this project. Drop your dataset into
config.DATA_DIR following the structure above before running main.py.
"""

import os
import random

import torch
from torch.utils.data import Subset, DataLoader, random_split
from torchvision import datasets, transforms

import config


def check_dataset_present():
    """Verify the dataset folder exists and looks populated.

    Returns (ok: bool, message: str)
    """
    if not os.path.isdir(config.DATA_DIR):
        return False, (
            f"Dataset folder '{config.DATA_DIR}/' not found.\n"
            f"Create it and add one subfolder per class, e.g.:\n"
            f"  {config.DATA_DIR}/class_1/*.jpg\n"
            f"  {config.DATA_DIR}/class_2/*.jpg\n"
        )

    class_dirs = [
        d for d in os.listdir(config.DATA_DIR)
        if os.path.isdir(os.path.join(config.DATA_DIR, d))
    ]
    if len(class_dirs) < 2:
        return False, (
            f"'{config.DATA_DIR}/' needs at least 2 class subfolders "
            f"(found {len(class_dirs)}: {class_dirs}).\n"
            f"Expected layout:\n"
            f"  {config.DATA_DIR}/class_1/*.jpg\n"
            f"  {config.DATA_DIR}/class_2/*.jpg\n"
        )

    total_images = 0
    for d in class_dirs:
        folder = os.path.join(config.DATA_DIR, d)
        total_images += len([
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
        ])

    if total_images == 0:
        return False, (
            f"Found class folders {class_dirs} but no image files inside "
            f"them (.jpg/.jpeg/.png/.bmp/.tif). Add your images and rerun."
        )

    return True, f"Found {total_images} images across classes: {class_dirs}"


def get_transforms():
    if config.CHANNELS == 1:
        return transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
    return transforms.Compose([
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.Lambda(lambda img: img.convert("RGB")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def load_full_dataset():
    """Load the full dataset via ImageFolder.

    Returns:
        dataset: torchvision ImageFolder dataset
        class_names: list of class names, e.g. ['no_tumor', 'tumor']
    """
    dataset = datasets.ImageFolder(root=config.DATA_DIR, transform=get_transforms())
    return dataset, dataset.classes


def train_test_split(dataset):
    """Split the full dataset into train/test subsets."""
    n_total = len(dataset)
    n_test = int(n_total * config.TEST_SPLIT)
    n_train = n_total - n_test
    generator = torch.Generator().manual_seed(config.SEED)
    train_set, test_set = random_split(dataset, [n_train, n_test], generator=generator)
    return train_set, test_set


def split_among_hospitals(train_set, n_hospitals=None, non_iid=None):
    """Partition the training set across simulated hospitals.

    IID mode: each hospital gets a random, roughly equal, roughly
    class-balanced share.

    Non-IID mode: data is grouped by class then divided into shards
    that are dealt out round-robin, so hospitals end up with different
    class proportions -- similar to how, in real life, a specialist
    center sees a different case mix than a general hospital.

    Returns:
        list of torch.utils.data.Subset, one per hospital
    """
    n_hospitals = n_hospitals or config.N_HOSPITALS
    non_iid = config.NON_IID if non_iid is None else non_iid

    rng = random.Random(config.SEED)
    indices = list(range(len(train_set)))

    if not non_iid:
        rng.shuffle(indices)
        chunks = [indices[i::n_hospitals] for i in range(n_hospitals)]
        return [Subset(train_set, chunk) for chunk in chunks]

    # Non-IID: sort samples by label, then deal out contiguous shards
    # round-robin across hospitals so class distributions differ.
    def get_label(i):
        # train_set is a Subset of an ImageFolder; .dataset.targets holds
        # labels for the *original* dataset, indexed by the original index.
        original_idx = train_set.indices[i]
        return train_set.dataset.targets[original_idx]

    indices.sort(key=get_label)

    n_shards = n_hospitals * 2  # 2 shards per hospital -> some class mixing
    shard_size = max(1, len(indices) // n_shards)
    shards = [indices[i:i + shard_size] for i in range(0, len(indices), shard_size)]
    rng.shuffle(shards)

    hospital_indices = [[] for _ in range(n_hospitals)]
    for i, shard in enumerate(shards):
        hospital_indices[i % n_hospitals].extend(shard)

    return [Subset(train_set, idxs) for idxs in hospital_indices]


def make_loader(dataset, shuffle=True):
    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
    )
