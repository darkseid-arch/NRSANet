"""Calibrated real-valued SAR inputs, binary/RGB label maps and source-safe splits."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF, InterpolationMode

from .scattering import ScatteringConfig, ScatteringPrior


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@dataclass
class InputSpec:
    scale: float | None = None
    offset: float = 0.
    bands: tuple | None = None
    layout: str = "hwc"

    def __post_init__(self):
        if self.scale is not None and self.scale <= 0 or self.layout not in {"hwc", "chw"}:
            raise ValueError("Input scale must be positive and layout must be hwc or chw")
        if self.bands is not None and len(self.bands) != 3:
            raise ValueError("Select exactly three real-valued bands")

    def to_dict(self):
        return asdict(self)


def read_image(path, spec=None):
    spec = spec or InputSpec()
    path = Path(path)
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
        if spec.layout == "chw" and array.ndim == 3:
            array = array.transpose(1, 2, 0)
    else:
        with Image.open(path) as stream:
            array = np.array(stream)
    if np.iscomplexobj(array):
        raise ValueError("Complex SAR arrays need an explicit amplitude/polarimetric conversion before this real-valued model")
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim != 3:
        raise ValueError("Expected a 2-D grayscale or HWC SAR input")
    if spec.bands is not None:
        array = array[:, :, list(spec.bands)]
    if array.shape[2] != 3:
        raise ValueError("Input has other than three channels; configure an explicit three-band selection")
    divisor = spec.scale
    if divisor is None:
        divisor = np.iinfo(array.dtype).max if np.issubdtype(array.dtype, np.integer) else 1.
    array = (array.astype(np.float32)-spec.offset)/divisor
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError("Input is outside [0,1]; supply a fixed scale/offset calibrated on training data")
    return array


def read_mask(path, classes, palette=None):
    with Image.open(path) as stream:
        array = np.array(stream)
    if array.ndim == 3:
        if palette is None:
            raise ValueError("RGB annotations require an explicit palette mapping")
        result = np.full(array.shape[:2], 255, np.int64)
        for entry in palette:
            result[np.all(array[:, :, :3] == entry["rgb"], axis=-1)] = entry["id"]
        array = result
    if array.ndim != 2 or not np.isin(array, list(range(classes))+[255]).all():
        raise ValueError("Mask must contain class IDs 0..K-1 or ignore ID 255")
    return array.astype(np.int64)


class SegmentationDataset(Dataset):
    def __init__(self, manifest, num_classes, templates, size=256, augment=False, input_spec=None,
                 palette=None, scattering_config=None):
        self.manifest = Path(manifest).resolve()
        self.rows = read_json(manifest)
        if not isinstance(self.rows, list) or not self.rows or size < 32:
            raise ValueError("Need a nonempty image/mask manifest and size >= 32")
        self.num_classes, self.size, self.augment = num_classes, size, augment
        self.input_spec, self.palette = input_spec or InputSpec(), palette
        self.prior = ScatteringPrior(num_classes, templates, scattering_config or ScatteringConfig())
        self.images = [(self.manifest.parent/row["image"]).resolve() for row in self.rows]
        self.masks = [(self.manifest.parent/row["mask"]).resolve() for row in self.rows]
        self.groups = {str(row["group"]) for row in self.rows if "group" in row}
        if len(set(self.images)) != len(self.images) or len(set(self.masks)) != len(self.masks):
            raise ValueError("Duplicate image or mask paths within a split")
        if not all(p.is_file() for p in [*self.images, *self.masks]):
            raise ValueError("A manifest image or mask file is missing")

    def __len__(self):
        return len(self.rows)

    def raw(self, index):
        image = read_image(self.images[index], self.input_spec)
        mask = read_mask(self.masks[index], self.num_classes, self.palette)
        if image.shape[:2] != mask.shape:
            raise ValueError("Image/mask sizes differ")
        return image, mask

    def __getitem__(self, index):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        image, mask = self.raw(index)
        original = mask.shape
        x, y = torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask)[None]
        if self.augment and min(y.shape[-2:]) >= self.size:
            top = random.randint(0, y.shape[-2]-self.size)
            left = random.randint(0, y.shape[-1]-self.size)
            x, y = x[:, top:top+self.size, left:left+self.size], y[:, top:top+self.size, left:left+self.size]
        else:
            x = TF.resize(x, [self.size, self.size], interpolation=InterpolationMode.BILINEAR, antialias=True)
            y = TF.resize(y, [self.size, self.size], interpolation=InterpolationMode.NEAREST)
        if self.augment:
            angle = random.choice([0, -45, 45, -90, 90, -135, 135, 180])
            x = TF.rotate(x, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
            y = TF.rotate(y, angle, interpolation=InterpolationMode.NEAREST, fill=255)
            for axis in (-1, -2):
                if random.random() < .5:
                    x, y = x.flip(axis), y.flip(axis)
        p = self.prior(x.permute(1, 2, 0).numpy())
        return x, y[0].long(), torch.from_numpy(p), {"image": str(self.images[index]), "original_size": original}


def validate_disjoint(left, right):
    if set(left.images) & set(right.images) or set(left.masks) & set(right.masks) or left.groups & right.groups:
        raise ValueError("Training/validation share source images, masks or groups")


def collate(batch):
    image, mask, prior, metadata = zip(*batch)
    return torch.stack(image), torch.stack(mask), torch.stack(prior), list(metadata)


def inverse_frequency(counts):
    counts = np.asarray(counts, dtype=np.float64)
    weights = np.zeros_like(counts)
    present = counts > 0
    if not present.any():
        raise ValueError("Training labels have no valid pixels")
    weights[present] = 1/counts[present]
    weights[present] /= weights[present].mean()
    return weights.astype(np.float32)
