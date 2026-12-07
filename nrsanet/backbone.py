"""Four-stage PVT-v1 feature encoder with optional classification-weight import."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class PatchEmbedding(nn.Module):
    def __init__(self, cin, channels, patch):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv2d(cin, channels, patch, patch)
        self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x):
        x = F.pad(x, (0, (-x.shape[-1]) % self.patch, 0, (-x.shape[-2]) % self.patch))
        x = self.proj(x)
        h, w = x.shape[-2:]
        return self.norm(x.flatten(2).transpose(1, 2)), h, w


class SpatialReductionAttention(nn.Module):
    def __init__(self, channels, heads, ratio):
        super().__init__()
        self.heads, self.ratio = heads, ratio
        self.q = nn.Linear(channels, channels)
        self.kv = nn.Linear(channels, channels*2)
        self.proj = nn.Linear(channels, channels)
        if ratio > 1:
            self.sr = nn.Conv2d(channels, channels, ratio, ratio)
            self.norm = nn.LayerNorm(channels, eps=1e-6)

    def forward(self, x, h, w):
        batch, n, c = x.shape
        q = self.q(x).reshape(batch, n, self.heads, c//self.heads).transpose(1, 2)
        reduced = x
        if self.ratio > 1:
            image = x.transpose(1, 2).reshape(batch, c, h, w)
            image = F.pad(image, (0, max(0, self.ratio-w), 0, max(0, self.ratio-h)))
            reduced = self.norm(self.sr(image).flatten(2).transpose(1, 2))
        kv = self.kv(reduced).reshape(batch, -1, 2, self.heads, c//self.heads).permute(2, 0, 3, 1, 4)
        output = F.scaled_dot_product_attention(q, kv[0], kv[1])
        return self.proj(output.transpose(1, 2).reshape(batch, n, c))


class MLP(nn.Module):
    def __init__(self, channels, ratio):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(channels, channels*ratio), nn.Linear(channels*ratio, channels)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, channels, heads, sr, expansion):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(channels, eps=1e-6), nn.LayerNorm(channels, eps=1e-6)
        self.attn, self.mlp = SpatialReductionAttention(channels, heads, sr), MLP(channels, expansion)

    def forward(self, x, h, w):
        x = x+self.attn(self.norm1(x), h, w)
        return x+self.mlp(self.norm2(x))


class PVT(nn.Module):
    def __init__(self, variant="small"):
        super().__init__()
        if variant == "demo":
            self.channels, depths, heads, expansions = [16, 32, 64, 96], [1]*4, [1, 2, 4, 4], [2]*4
        else:
            self.channels = [64, 128, 320, 512]
            depths = {"tiny": [2, 2, 2, 2], "small": [3, 4, 6, 3]}[variant]
            heads, expansions = [1, 2, 5, 8], [8, 8, 4, 4]
        for i in range(4):
            setattr(self, f"patch_embed{i+1}", PatchEmbedding(3 if i == 0 else self.channels[i-1], self.channels[i], 4 if i == 0 else 2))
            side = 56//2**i
            position = nn.Parameter(torch.empty(1, side*side, self.channels[i]))
            nn.init.trunc_normal_(position, std=.02)
            setattr(self, f"pos_embed{i+1}", position)
            setattr(self, f"block{i+1}", nn.ModuleList([Block(self.channels[i], heads[i], [8, 4, 2, 1][i], expansions[i]) for _ in range(depths[i])]))
        self.norm = nn.LayerNorm(self.channels[-1], eps=1e-6)

    def forward(self, image):
        outputs = []
        for i in range(4):
            x, h, w = getattr(self, f"patch_embed{i+1}")(image)
            position = getattr(self, f"pos_embed{i+1}")
            side = math.isqrt(position.shape[1])
            position = F.interpolate(position.transpose(1, 2).reshape(1, -1, side, side), size=(h, w), mode="bilinear", align_corners=False)
            x = x+position.flatten(2).transpose(1, 2)
            for block in getattr(self, f"block{i+1}"):
                x = block(x, h, w)
            if i == 3:
                x = self.norm(x)
            image = x.transpose(1, 2).reshape(x.shape[0], -1, h, w)
            outputs.append(image)
        return outputs

    def load_pretrained(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state.get("model", state))
        mapped = {}
        for key, value in state.items():
            key = key.removeprefix("module.").removeprefix("backbone.")
            if key.startswith("head.") or key == "cls_token":
                continue
            if key == "pos_embed4" and value.shape[1] == self.pos_embed4.shape[1]+1:
                value = value[:, 1:]
            mapped[key] = value
        self.load_state_dict(mapped, strict=True)
