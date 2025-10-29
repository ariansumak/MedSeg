from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

__all__ = ("BCELoss", "DiceLoss", "FocalLoss", "BCELoss_TotalVariation")


class BCELoss(nn.Module):
    """Binary cross entropy loss with logits."""

    def __init__(self, weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss(weight=weight)

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        return self.loss(y_pred, y_true)


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation."""

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(y_pred)
        intersection = (probs * y_true).sum(dim=(1, 2, 3))
        denominator = probs.sum(dim=(1, 2, 3)) + y_true.sum(dim=(1, 2, 3))
        dice = (2 * intersection + self.eps) / (denominator + self.eps)
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    """Binary focal loss as introduced by Lin et al. (2017)."""

    def __init__(self, gamma: float = 2.0, alpha: Optional[float] = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(y_pred, y_true, reduction="none")
        probs = torch.sigmoid(y_pred)
        p_t = y_true * probs + (1 - y_true) * (1 - probs)
        focal_weight = (1 - p_t) ** self.gamma
        if self.alpha is not None:
            alpha_t = y_true * self.alpha + (1 - y_true) * (1 - self.alpha)
            focal_weight = focal_weight * alpha_t
        loss = focal_weight * bce
        return loss.mean()


class BCELoss_TotalVariation(nn.Module):
    """Binary cross entropy with total variation regularisation."""

    def __init__(self, tv_weight: float = 0.1) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.tv_weight = tv_weight

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(y_pred, y_true)
        probs = torch.sigmoid(y_pred)
        tv_h = torch.abs(probs[:, :, 1:, :] - probs[:, :, :-1, :]).mean()
        tv_w = torch.abs(probs[:, :, :, 1:] - probs[:, :, :, :-1]).mean()
        tv_loss = tv_h + tv_w
        return bce_loss + self.tv_weight * tv_loss
