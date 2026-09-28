import torch
import torch.nn as nn


class BinaryAccuracy(nn.Module):
    def __init__(self, threshold: float = 0.5, from_logits: bool = True):
        super().__init__()
        self.threshold = threshold
        self.from_logits = from_logits

    def forward(self, outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = outputs.squeeze(-1)
            if self.from_logits:
                outputs = outputs.sigmoid()
            predictions = outputs >= self.threshold
            return (predictions == targets.bool()).float().mean()
