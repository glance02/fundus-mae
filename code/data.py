"""Fundus image loading and reproducible train/validation splits."""

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def image_files(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def pretrain_split(root, fraction, seed, limit=None):
    groups = defaultdict(list)
    for path in image_files(root):
        stem = path.stem.lower()
        # The original EyePACS filenames use <patient>_left and <patient>_right.
        patient = stem.rsplit('_', 1)[0] if stem.endswith(('_left', '_right')) else str(path)
        groups[patient].append(path)
    patients = sorted(groups)
    random.Random(seed).shuffle(patients)
    if limit is not None:
        patients = patients[:limit]
    if len(patients) < 2:
        raise ValueError(f'Need at least two image groups under {root}')
    count = min(len(patients) - 1, max(1, round(len(patients) * fraction)))
    return ([p for key in patients[count:] for p in groups[key]],
            [p for key in patients[:count] for p in groups[key]])


def fives_pairs(root, split):
    originals = {p.name: p for p in image_files(root / split / 'Original')}
    masks = {p.name: p for p in image_files(root / split / 'Ground truth')}
    if not originals or originals.keys() != masks.keys():
        raise ValueError(f'Expected matching Original and Ground truth filenames under {root / split}')
    return [(originals[name], masks[name]) for name in sorted(originals)]


def fives_split(root, fraction, seed):
    groups = defaultdict(list)
    for pair in fives_pairs(root, 'train'):
        # FIVES filenames end in the diagnosis category, e.g. 100_D.png.
        groups[pair[0].stem.rsplit('_', 1)[-1]].append(pair)
    rng = random.Random(seed)
    train, validation = [], []
    for pairs in groups.values():
        rng.shuffle(pairs)
        count = min(len(pairs) - 1, max(1, round(len(pairs) * fraction)))
        validation.extend(pairs[:count])
        train.extend(pairs[count:])
    if not train or not validation:
        raise ValueError('FIVES needs both training and validation images')
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def image_tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1) / 255


class FundusImages(Dataset):
    def __init__(self, paths, size):
        self.paths = paths
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as raw:
            image = ImageOps.exif_transpose(raw).convert('RGB')
        image = ImageOps.pad(image, (self.size, self.size), Image.Resampling.BILINEAR)
        return image_tensor(image)


class VesselImages(Dataset):
    def __init__(self, pairs, size, augment=False):
        self.pairs = pairs
        self.size = size
        self.augment = augment

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        with Image.open(image_path) as raw:
            image = raw.convert('RGB')
        with Image.open(mask_path) as raw:
            mask = raw.convert('L')
        if image.size != mask.size:
            raise ValueError(f'Image and mask sizes differ: {image_path} and {mask_path}')
        size = (self.size, self.size)
        image = image.resize(size, Image.Resampling.BILINEAR)
        mask = mask.resize(size, Image.Resampling.NEAREST)
        if self.augment and torch.rand(()).item() < 0.5:
            image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
        target = torch.from_numpy((np.asarray(mask) > 0).astype(np.float32)).unsqueeze(0)
        return image_tensor(image), target
