"""Adversarial loss functions based on KL divergence."""

import torch
import torch.nn.functional as F
from torch import nn


class KLDivergenceToMaskedUniformLoss(nn.Module):
    """Untargeted adversarial loss.

    Pushes the model's output distribution toward a uniform distribution
    over all classes except the original predicted class.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, logits: torch.Tensor, initial_preds: torch.Tensor) -> torch.Tensor:
        """Compute KL(probs || masked_uniform).

        Args:
            logits: Model logits of shape [batch_size, num_classes].
            initial_preds: One-hot or logit tensor of shape [batch_size, num_classes]
                indicating the original class to mask out.
        """
        initial_classes = initial_preds.argmax(dim=-1)
        batch_size = logits.size(0)
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)

        target = torch.full_like(probs, 1.0 / (self.num_classes - 1))
        target[torch.arange(batch_size, device=logits.device), initial_classes] = 0.0

        kl = torch.sum(probs * (log_probs - torch.log(target + 1e-12)), dim=1)
        return kl.mean()


class KLDivergenceToTargetLoss(nn.Module):
    """Targeted adversarial loss.

    Pushes the model's output distribution toward a specific target class.
    """

    def __init__(self, num_classes: int, target_class: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.target_class = target_class

    def forward(self, logits: torch.Tensor, initial_preds: torch.Tensor) -> torch.Tensor:
        """Compute KL(probs || target_one_hot)."""
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)

        target = torch.zeros_like(probs)
        target[:, self.target_class] = 1.0

        kl = torch.sum(probs * (log_probs - torch.log(target + 1e-12)), dim=1)
        return kl.mean()
