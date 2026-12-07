"""Scattering attention, noise-aware differences, adaptive outlook and linear SSMs."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class Conv(nn.Sequential):
    def __init__(self, cin, cout, kernel=3):
        groups = min(16, max(1, cout//4))
        while cout % groups:
            groups -= 1
        super().__init__(nn.Conv2d(cin, cout, kernel, padding=kernel//2, bias=False), nn.GroupNorm(groups, cout), nn.ReLU())


class SafeBN(nn.BatchNorm2d):
    def forward(self, x):
        if self.training and x.numel()//x.shape[1] == 1:
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, self.momentum, self.eps)
        return super().forward(x)


class SDAM(nn.Module):
    def __init__(self, channels, classes, reduction=16):
        super().__init__()
        hidden = max(4, channels//reduction)
        self.mlp = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.ReLU(), nn.Conv2d(hidden, channels, 1))
        self.scattering_channels = nn.Conv2d(classes, channels, 1)
        self.spatial = nn.Conv2d(2, 1, 7, padding=3)

    def forward(self, x, prior):
        prior = F.interpolate(prior, size=x.shape[-2:], mode="bilinear", align_corners=False)
        strength, classes = prior[:, :1], prior[:, 1:]
        channel = (self.mlp(x.mean((2, 3), keepdim=True))+self.mlp(x.amax((2, 3), keepdim=True))).sigmoid()
        scattering_weight = self.scattering_channels(classes.mean((2, 3), keepdim=True)).sigmoid()
        enhanced = x*channel*scattering_weight
        spatial = torch.cat((enhanced.mean(1, keepdim=True), enhanced.amax(1, keepdim=True)), dim=1)
        attention = (self.spatial(spatial)*strength).sigmoid()
        return x*strength+enhanced*attention


def local_variance(x, window=3):
    padding = window//2
    padded = F.pad(x, (padding,)*4, mode="replicate")
    mean = F.avg_pool2d(padded, window, stride=1)
    mean_square = F.avg_pool2d(padded.square(), window, stride=1)
    return (mean_square-mean.square()).clamp_min(0).mean(1, keepdim=True)


class NBDM(nn.Module):
    def __init__(self, channels, alpha=.5, beta=5., steps=1):
        super().__init__()
        self.alpha, self.beta, self.steps = alpha, beta, steps
        self.context = nn.Conv2d(channels, channels, 1)
        self.kernel = nn.Parameter(torch.zeros(channels, 9))
        self.time_step = nn.Parameter(torch.tensor(-2.))
        self.fuse = Conv(channels*5, channels, 1)

    def difference(self, x):
        b, c, h, w = x.shape
        noise = local_variance(x)
        coefficient = (-self.beta*noise).exp()*(1-self.alpha*noise).clamp(0, 1)
        context = F.normalize(self.context(x), dim=1, eps=1e-6)
        neighbor_x = F.unfold(F.pad(x, (1,)*4, mode="replicate"), 3).reshape(b, c, 9, h, w)
        neighbor_v = F.unfold(F.pad(context, (1,)*4, mode="replicate"), 3).reshape(b, c, 9, h, w)
        similarity = (neighbor_v*context[:, :, None]).sum(1, keepdim=True).clamp_min(0)
        gates = F.unfold(F.pad(coefficient, (1,)*4, mode="replicate"), 3).reshape(b, 1, 9, h, w)
        weight = self.kernel.softmax(-1)[None, :, :, None, None]
        difference = (weight*similarity*gates*(neighbor_x-x[:, :, None])).sum(2)
        return difference, noise

    def forward(self, x):
        propagated = x
        for _ in range(self.steps):
            difference, noise = self.difference(propagated)
            propagated = propagated+self.time_step.sigmoid()*difference
        scales = [F.interpolate(F.adaptive_avg_pool2d(x, (max(1, x.shape[-2]//scale), max(1, x.shape[-1]//scale))),
                                size=x.shape[-2:], mode="bilinear", align_corners=False) for scale in (2, 4)]
        return self.fuse(torch.cat((x, propagated, propagated-x, *scales), dim=1)), noise


class GlobalAttention(nn.Module):
    def __init__(self, channels, heads=4, chunk=128, checkpoint_attention=True):
        super().__init__()
        self.heads, self.chunk, self.checkpoint_attention = heads, chunk, checkpoint_attention
        self.qkv, self.output = nn.Linear(channels, channels*3), nn.Linear(channels, channels)

    def forward(self, x):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        q, k, v = self.qkv(tokens).reshape(b, h*w, 3, self.heads, c//self.heads).permute(2, 0, 3, 1, 4)
        parts = []
        for start in range(0, h*w, self.chunk):
            query = q[:, :, start:start+self.chunk]
            if self.training and self.checkpoint_attention and torch.is_grad_enabled():
                parts.append(checkpoint(F.scaled_dot_product_attention, query, k, v, use_reentrant=False))
            else:
                parts.append(F.scaled_dot_product_attention(query, k, v))
        result = torch.cat(parts, dim=2).transpose(1, 2).reshape(b, h*w, c)
        return self.output(result).transpose(1, 2).reshape(b, c, h, w)


class AdaptiveLocalAggregation(nn.Module):
    def __init__(self, channels, windows=(3, 5, 7)):
        super().__init__()
        self.windows = windows
        self.selector = nn.Conv2d(channels, len(windows), 1)
        self.kernels = nn.ModuleList([nn.Conv2d(channels, size*size, 1) for size in windows])

    def forward(self, x):
        b, c, h, w = x.shape
        selection = self.selector(x).softmax(1)
        result = torch.zeros_like(x)
        for i, (size, predictor) in enumerate(zip(self.windows, self.kernels)):
            values = F.unfold(F.pad(x, (size//2,)*4, mode="replicate"), size).reshape(b, c, size*size, h, w)
            attention = predictor(x).softmax(1)[:, None]
            result = result+(values*attention).sum(2)*selection[:, i:i+1]
        return result


class AVEO(nn.Module):
    def __init__(self, channels, heads=4, chunk=128, checkpoint_attention=True):
        super().__init__()
        self.stage_weights = nn.Parameter(torch.zeros(4))
        self.overlap = nn.Sequential(Conv(channels, channels), Conv(channels, channels), Conv(channels, channels))
        self.offsets = nn.ModuleList([nn.Conv2d(channels, 2, 3, padding=1) for _ in range(3)])
        self.scale_weights = nn.Linear(channels, 3)
        self.global_attention = GlobalAttention(channels, heads, chunk, checkpoint_attention)
        self.local = AdaptiveLocalAggregation(channels)
        self.balance = nn.Parameter(torch.tensor(0.))
        self.hierarchy = Conv(channels*4, channels, 1)

    def sample(self, x, index):
        factor = (1, 2, 4)[index]
        size = (max(1, x.shape[-2]//factor), max(1, x.shape[-1]//factor))
        x = F.adaptive_avg_pool2d(x, size)
        offsets = self.offsets[index](x).tanh()*2
        yy, xx = torch.meshgrid(torch.arange(size[0], device=x.device), torch.arange(size[1], device=x.device), indexing="ij")
        grid = torch.stack((2*(xx+.5)/size[1]-1, 2*(yy+.5)/size[0]-1), dim=-1).to(x.dtype)
        offsets = offsets.permute(0, 2, 3, 1)*x.new_tensor([2/size[1], 2/size[0]])
        return F.grid_sample(x, grid[None]+offsets, mode="bilinear", padding_mode="border", align_corners=False)

    def forward(self, features, index):
        size = features[index].shape[-2:]
        combined = sum(weight*F.interpolate(feature, size=size, mode="bilinear", align_corners=False)
                       for weight, feature in zip(self.stage_weights.softmax(0), features))
        x = self.overlap(combined)
        scales = [F.interpolate(self.sample(x, i), size=size, mode="bilinear", align_corners=False) for i in range(3)]
        weights = self.scale_weights(x.mean((2, 3))).softmax(-1)
        multiscale = sum(feature*weights[:, i, None, None, None] for i, feature in enumerate(scales))
        balance = self.balance.sigmoid()
        attended = balance*self.global_attention(multiscale)+(1-balance)*self.local(multiscale)
        stacked = torch.cat((attended, *scales), dim=1)
        return self.hierarchy(stacked+stacked.mean((2, 3), keepdim=True))


class LinearSSM(nn.Module):
    """Diagonal stable linear recurrence, evaluated by exact causal FFT convolution."""
    def __init__(self, channels, state_dim):
        super().__init__()
        self.transition = nn.Parameter(torch.zeros(state_dim))
        self.input = nn.Linear(channels, state_dim, bias=False)
        self.output = nn.Linear(state_dim, channels, bias=False)

    def forward(self, sequence):
        original_dtype = sequence.dtype
        values = self.input(sequence)
        dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        values = values.to(dtype).transpose(1, 2)
        length = sequence.shape[1]
        a = .99*self.transition.to(dtype).sigmoid()
        kernel = a[:, None]**torch.arange(length, device=sequence.device, dtype=dtype)
        nfft = 1 << (2*length-1).bit_length()
        states = torch.fft.irfft(torch.fft.rfft(values, n=nfft)*torch.fft.rfft(kernel, n=nfft)[None], n=nfft)[..., :length]
        return self.output(states.transpose(1, 2).to(original_dtype))


class BCSA(nn.Module):
    def __init__(self, channels, state_dim=32, reduction=16, outer_sigmoid=True):
        super().__init__()
        self.norm = SafeBN(channels)
        self.forward_state, self.backward_state = LinearSSM(channels, state_dim), LinearSSM(channels, state_dim)
        self.forward_weight, self.backward_weight = nn.Linear(channels, channels), nn.Linear(channels, channels)
        hidden = max(4, channels//reduction)
        def gate():
            return nn.Sequential(nn.Conv1d(channels, hidden, 1), nn.ReLU(), nn.Conv1d(hidden, channels, 1), nn.Sigmoid())
        self.horizontal, self.vertical = gate(), gate()
        self.outer_sigmoid = outer_sigmoid

    def scan(self, x):
        return self.forward_weight(self.forward_state(x))+self.backward_weight(self.backward_state(x.flip(1)).flip(1))

    def forward(self, x):
        x = self.norm(x)
        b, c, h, w = x.shape
        rows = self.scan(x.permute(0, 2, 3, 1).reshape(b*h, w, c)).reshape(b, h, w, c).permute(0, 3, 1, 2)
        columns = self.scan(x.permute(0, 3, 2, 1).reshape(b*w, h, c)).reshape(b, w, h, c).permute(0, 3, 2, 1)
        gates = self.horizontal(x.mean(3))[:, :, :, None]*self.vertical(x.mean(2))[:, :, None, :]
        if self.outer_sigmoid:
            gates = gates.sigmoid()
        return .5*(rows+columns)*gates
