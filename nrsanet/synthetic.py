"""Synthetic reflectivity fields and multiplicative Gamma speckle for software checks."""
from pathlib import Path
import json
import numpy as np
from PIL import Image

NAMES = ["water", "vegetation", "built_area"]
COLORS = [[47, 137, 222], [87, 179, 104], [229, 128, 73]]


def make_scene(seed, size=64, looks=4):
    if looks <= 0:
        raise ValueError("Number of looks must be positive")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    mask = np.ones((size, size), np.int64)
    river = np.abs(xx-size*(.27+.07*np.sin(yy/(size/5)))) < .095*size
    mask[river] = 0
    mask[int(.18*size):int(.51*size), int(.59*size):int(.89*size)] = 2
    mask[int(.66*size):int(.89*size), int(.53*size):int(.84*size)] = 2
    reflectivity = np.array([.09, .32, .70])[mask]
    reflectivity += .018*np.sin(xx/2)*np.cos(yy/3)
    speckle = rng.gamma(looks, 1/looks, mask.shape)
    intensity = (reflectivity*speckle).clip(0, 1).astype(np.float32)
    return np.repeat(intensity[:, :, None], 3, axis=2), mask


def write_demo_data(output, count=8, size=64):
    if count < 4 or size < 32:
        raise ValueError("Need count >= 4 and size >= 32")
    root = Path(output); (root/"images").mkdir(parents=True, exist_ok=True); (root/"masks").mkdir(exist_ok=True)
    rows = []
    for i in range(count):
        image, mask = make_scene(100+i, size)
        name = f"scene_{i:03d}.png"
        Image.fromarray(np.rint(image*255).astype(np.uint8)).save(root/"images"/name)
        Image.fromarray(mask.astype(np.uint8)).save(root/"masks"/name)
        rows.append({"image": "images/"+name, "mask": "masks/"+name, "group": f"synthetic_scene_{i:03d}"})
    train = max(1, count//2); val = max(1, (count-train)//2)
    for name, selected in {"train": rows[:train], "val": rows[train:train+val], "test": rows[train+val:]}.items():
        (root/f"{name}.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    return root
