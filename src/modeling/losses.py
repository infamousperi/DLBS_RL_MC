import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import config as C
from .data import SegmentationDataset


def compute_class_weights(pairs, resolution=(360, 640), num_classes=C.NUM_CLASSES):
    """ENet weights 1 / ln(1.02 + pixel share), scaled to sum to num_classes. Returns (weights, pixel shares)."""
    counts = np.zeros(num_classes, dtype=np.float64)
    dataset = SegmentationDataset(pairs, resolution, car_only=num_classes == 2)
    for _, y in DataLoader(dataset, batch_size=8):
        counts += np.bincount(y.numpy().ravel(), minlength=num_classes)[:num_classes]
    shares = counts / counts.sum()
    weights = 1.0 / np.log(1.02 + shares)
    return torch.tensor(weights / weights.sum() * num_classes, dtype=torch.float32), shares


def pixel_cross_entropy(logits, target, weight=None):
    """Per-pixel cross-entropy from log-softmax and one-hot targets. Same values as F.cross_entropy, but its CUDA
    backward pass is deterministic."""
    one_hot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    loss = -(F.log_softmax(logits.float(), dim=1) * one_hot).sum(dim=1)
    return loss * weight[target] if weight is not None else loss


class DiceLoss(nn.Module):
    def __init__(self, num_classes=C.NUM_CLASSES, smooth=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, target):
        probs = F.softmax(logits.float(), dim=1)
        one_hot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dims)
        dice = (2 * inter + self.smooth) / (probs.sum(dims) + one_hot.sum(dims) + self.smooth)
        return 1 - dice.mean()


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits, target):
        ce = pixel_cross_entropy(logits, target, self.weight)
        return ((1 - torch.exp(-ce)) ** self.gamma * ce).mean()


def small_object_pixel_weights(target, strength, window):
    """1 for background; 1 + strength * (1 - share of object pixels in the surrounding window) for object
    pixels, so pixels of small, isolated objects weigh up to 1 + strength."""
    objects = (target > 0).float().unsqueeze(1)
    density = F.avg_pool2d(objects, window, stride=1, padding=window // 2, count_include_pad=False)
    return (1 + strength * objects * (1 - density)).squeeze(1)


class CrossEntropyLoss(nn.Module):
    """Cross-entropy with optional class weights and optional extra weight on small objects."""

    def __init__(self, weight=None, small_object_weight=0.0):
        super().__init__()
        self.weight = weight
        self.small_object_weight = small_object_weight

    def forward(self, logits, target):
        pixel_weights = self.weight[target] if self.weight is not None else torch.ones_like(target, dtype=torch.float32)
        if self.small_object_weight > 0:
            window = 2 * (target.shape[-2] // 32) + 1
            pixel_weights = pixel_weights * small_object_pixel_weights(target, self.small_object_weight, window)
        return (pixel_cross_entropy(logits, target) * pixel_weights).sum() / pixel_weights.sum()


class WeightedCEDiceLoss(nn.Module):
    def __init__(self, weight=None, num_classes=C.NUM_CLASSES, dice_weight=1.0, small_object_weight=0.0):
        super().__init__()
        self.ce = CrossEntropyLoss(weight, small_object_weight)
        self.dice = DiceLoss(num_classes)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        return self.ce(logits, target) + self.dice_weight * self.dice(logits, target)


def build_loss(cfg, class_weights):
    weights = class_weights.to(C.DEVICE)
    losses = {
        "ce": lambda: CrossEntropyLoss(small_object_weight=cfg.small_object_weight),
        "wce": lambda: CrossEntropyLoss(weights, cfg.small_object_weight),
        "dice": lambda: DiceLoss(cfg.num_classes),
        "focal": lambda: FocalLoss(weight=weights, gamma=cfg.focal_gamma),
        "combo": lambda: WeightedCEDiceLoss(weights, cfg.num_classes, cfg.dice_weight, cfg.small_object_weight),
    }
    return losses[cfg.loss]()
