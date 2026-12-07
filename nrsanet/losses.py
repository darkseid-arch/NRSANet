import torch
from torch import nn
from torch.nn import functional as F


class HybridLoss(nn.Module):
    def __init__(self, weights, alpha=.5):
        super().__init__()
        if not 0 <= alpha <= 1:
            raise ValueError("Loss alpha must be in [0,1]")
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32))
        self.alpha = alpha

    def component(self, logits, target):
        valid = target != 255
        if not valid.any():
            return logits.sum()*0
        weight = self.weights.to(logits.device)
        ce = F.cross_entropy(logits, target, weight=weight, ignore_index=255, reduction="none")
        normalizer = weight[target[valid]].sum().clamp_min(1e-6)
        ce = ce[valid].sum()/normalizer
        truth = F.one_hot(target.masked_fill(~valid, 0), logits.shape[1]).permute(0, 3, 1, 2).float()*valid[:, None]
        probabilities = logits.softmax(1)*valid[:, None]
        intersection = (truth*probabilities).sum((0, 2, 3))
        denominator = truth.sum((0, 2, 3))+probabilities.sum((0, 2, 3))
        present = truth.sum((0, 2, 3)) > 0
        dice = (1-2*intersection[present]/denominator[present].clamp_min(1e-6)).mean()
        return self.alpha*ce+(1-self.alpha)*dice

    def forward(self, output, target):
        values = [self.component(stage, target) for stage in output["stages"]]
        return {"total": torch.stack(values).mean(), "stages": values}
