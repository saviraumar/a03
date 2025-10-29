import torch
import torch.nn as nn

class Dropout(nn.Module):
    def __init__(self, dropprob: float = 0.0):
        super().__init__()
        self.dropprob = float(dropprob)

    def set_dropprob(self, p: float):
        self.dropprob = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.dropprob <= 0.0:
            return x
        mask = (torch.rand_like(x) > self.dropprob).float()
        return (x * mask) / (1.0 - self.dropprob)
