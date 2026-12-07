from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .scattering import ScatteringConfig, ScatteringPrior


def resize_image(image, size):
    tensor = torch.from_numpy(image).permute(2, 0, 1)[None]
    return F.interpolate(tensor, size=(size, size), mode="bilinear", align_corners=False)[0]


@torch.no_grad()
def predict(model, image, templates, scattering_config=None, size=256, device="cpu", tile=None, overlap=32):
    prior = ScatteringPrior(model.config.num_classes, templates, scattering_config or ScatteringConfig())
    height, width = image.shape[:2]
    def single(array, restore):
        x = resize_image(array, size)
        p = torch.from_numpy(prior(x.permute(1, 2, 0).numpy()))[None].to(device)
        result = model(x[None].to(device), p)["logits"]
        return F.interpolate(result.float(), size=restore, mode="bilinear", align_corners=False)[0].cpu()
    if tile is None:
        logits = single(image, (height, width))
    else:
        if tile < 32 or not 0 <= overlap < tile:
            raise ValueError("Need tile >= 32 and 0 <= overlap < tile")
        logits = torch.zeros(model.config.num_classes, height, width)
        count = torch.zeros(1, height, width)
        def positions(length):
            return sorted(set([*range(0, max(length-tile, 0)+1, tile-overlap), max(length-tile, 0)]))
        for y in positions(height):
            for x in positions(width):
                crop = image[y:y+tile, x:x+tile]
                result = single(crop, crop.shape[:2])
                logits[:, y:y+crop.shape[0], x:x+crop.shape[1]] += result
                count[:, y:y+crop.shape[0], x:x+crop.shape[1]] += 1
        assert (count > 0).all()
        logits /= count
    return logits.softmax(0).numpy()


def colors_for(classes):
    base = [[41, 109, 189], [87, 176, 107], [234, 134, 67], [169, 113, 211], [215, 215, 215], [214, 87, 112], [199, 185, 80]]
    return [base[i % len(base)] for i in range(classes)]


def visualize(image, mask, colors, opacity=.55):
    rgb = np.rint(image.clip(0, 1)*255).astype(np.uint8)
    colored = np.asarray(colors, dtype=np.uint8)[mask]
    blended = np.rint(rgb*(1-opacity)+colored*opacity).clip(0, 255).astype(np.uint8)
    return Image.fromarray(colored), Image.fromarray(blended)


def export_prediction(image, probabilities, colors, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mask = probabilities.argmax(0)
    color, overlay = visualize(image, mask, colors)
    Image.fromarray(np.rint(image*255).astype(np.uint8)).save(output/"input.png")
    Image.fromarray(mask.astype(np.uint8 if len(colors) <= 255 else np.uint16)).save(output/"prediction_ids.png")
    color.save(output/"prediction_color.png")
    overlay.save(output/"overlay.png")
    Image.fromarray(np.rint(probabilities.max(0)*255).astype(np.uint8)).save(output/"confidence.png")
    np.save(output/"probabilities.npy", probabilities.astype(np.float32))
