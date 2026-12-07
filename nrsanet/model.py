from dataclasses import asdict, dataclass
import torch
from torch import nn
from torch.nn import functional as F

from .backbone import PVT
from .modules import AVEO, BCSA, Conv, NBDM, SDAM


@dataclass
class ModelConfig:
    num_classes: int = 5
    backbone: str = "small"
    channels: int = 64
    heads: int = 4
    state_dim: int = 32
    reduction: int = 16
    query_chunk: int = 128
    diffusion_steps: int = 1
    noise_alpha: float = .5
    noise_beta: float = 5.
    checkpoint_attention: bool = True
    coordinate_outer_sigmoid: bool = True

    def __post_init__(self):
        if self.backbone not in {"small", "tiny", "demo"}:
            raise ValueError("backbone must be small, tiny or demo")
        if min(self.num_classes, self.channels, self.heads, self.state_dim, self.reduction, self.query_chunk, self.diffusion_steps) < 1:
            raise ValueError("Model dimensions and iteration counts must be positive")
        if self.channels < 8 or self.channels % self.heads or self.noise_alpha < 0 or self.noise_beta < 0:
            raise ValueError("Invalid channel/head ratio or noise coefficients")

    def to_dict(self):
        return asdict(self)


class NRSANet(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = cfg = config or ModelConfig()
        c = cfg.channels
        self.backbone = PVT(cfg.backbone)
        self.projections = nn.ModuleList([nn.Conv2d(ch, c, 1) for ch in self.backbone.channels])
        self.scattering = nn.ModuleList([SDAM(c, cfg.num_classes, cfg.reduction) for _ in range(4)])
        self.noise = nn.ModuleList([NBDM(c, cfg.noise_alpha, cfg.noise_beta, cfg.diffusion_steps) for _ in range(4)])
        self.outlook = nn.ModuleList([AVEO(c, cfg.heads, cfg.query_chunk, cfg.checkpoint_attention) for _ in range(4)])
        self.coordinate = nn.ModuleList([BCSA(c, cfg.state_dim, cfg.reduction, cfg.coordinate_outer_sigmoid) for _ in range(4)])
        self.auxiliary = nn.ModuleList([nn.Conv2d(c, cfg.num_classes, 1) for _ in range(4)])
        self.head = nn.Sequential(Conv(c*4, c), nn.Conv2d(c, cfg.num_classes, 1))
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def forward(self, image, prior):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError("Expected Bx3xHxW images with H,W >= 32")
        if prior.shape[:2] != (image.shape[0], self.config.num_classes+1) or prior.shape[-2:] != image.shape[-2:]:
            raise ValueError("Scattering prior must be Bx(classes+1)xHxW at image resolution")
        features = [project(x) for project, x in zip(self.projections, self.backbone((image-self.mean)/self.std))]
        scattering, denoised, noise_maps = [], [], []
        for i, feature in enumerate(features):
            if i:
                feature = feature+F.interpolate(scattering[-1], size=feature.shape[-2:], mode="bilinear", align_corners=False)
            scattering.append(self.scattering[i](feature, prior))
        for i, feature in enumerate(scattering):
            if i:
                feature = feature+F.interpolate(denoised[-1], size=feature.shape[-2:], mode="bilinear", align_corners=False)
            result, noise = self.noise[i](feature)
            denoised.append(result)
            noise_maps.append(noise)
        attended = [block(denoised, i) for i, block in enumerate(self.outlook)]
        encoded = []
        for i, (block, feature) in enumerate(zip(self.coordinate, attended)):
            if i:
                feature = feature+F.interpolate(encoded[-1], size=feature.shape[-2:], mode="bilinear", align_corners=False)
            encoded.append(block(feature))
        size = encoded[0].shape[-2:]
        fused = torch.cat([F.interpolate(x, size=size, mode="bilinear", align_corners=False) for x in encoded], dim=1)
        logits = F.interpolate(self.head(fused), size=image.shape[-2:], mode="bilinear", align_corners=False)
        auxiliary = [F.interpolate(head(x), size=image.shape[-2:], mode="bilinear", align_corners=False) for head, x in zip(self.auxiliary, encoded)]
        return {"logits": logits, "stages": [logits, *auxiliary], "noise_maps": noise_maps}
