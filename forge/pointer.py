"""Independent language-conditioned spatial probes, one per full attention boundary."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Pointers(nn.Module):
    def __init__(self, layers=8, hidden=2560, width=128):
        super().__init__()
        self.keys = nn.Parameter(torch.randn(layers, hidden, width) / math.sqrt(hidden))
        self.query = nn.Parameter(torch.randn_like(self.keys) / math.sqrt(hidden))
        self.offset = nn.Parameter(torch.zeros(layers, width, 2))

    def forward(self, features):
        n, batch, tokens, dim = features.shape
        x = F.layer_norm(features.float(), (dim,))
        k = torch.bmm(x[:, :, :-1].reshape(n, -1, dim), self.keys)
        k = k.view(n, batch, tokens-1, -1)
        q = torch.bmm(x[:, :, -1], self.query)
        fused = F.normalize(k, dim=-1) * F.normalize(q[:, :, None], dim=-1)
        logits = fused.sum(-1) * 32.
        delta = torch.bmm(fused.flatten(1, 2), self.offset).view(n, batch, tokens-1, 2)
        return logits.float(), .5 + .5 * (delta.float() * 50).tanh()


def points(logits, offsets, grid):
    h, w = grid
    best = logits.argmax(-1)
    shift = offsets.gather(2, best[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    cells = torch.stack((best % w, best // w), -1)
    return (cells + shift) / shift.new_tensor([w, h])


def inside(xy, boxes):
    return ((xy >= boxes[..., :2]) & (xy < boxes[..., 2:])).all(-1)


def objective(logits, offsets, grid, boxes, teacher=None, student=None):
    h, w = grid
    center = (boxes[:, :2] + boxes[:, 2:]) / 2 * boxes.new_tensor([w, h])
    cell = center.long()
    target = (cell[:, 1] * w + cell[:, 0]).expand(logits.size(0), -1)
    location = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    shift = offsets.gather(2, target[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    loss = location + (shift - (center-cell)).square().sum(-1)
    if teacher is not None:
        # Freeze every other probe, including the teacher, during distillation.
        soft = (logits[teacher].detach()/2).softmax(-1)
        kd = F.kl_div((logits[student]/2).log_softmax(-1), soft, reduction="batchmean")
        return loss[student].mean() + kd
    return loss.mean(1).sum()
