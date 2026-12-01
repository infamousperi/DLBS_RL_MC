import time
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi

from . import config as C
from .data import TEST_PAINTS, TEST_ROTATIONS, SegmentationDataset, largest_complete_car_share, make_eval_loader


class ConfusionMatrix:
    def __init__(self, num_classes=C.NUM_CLASSES):
        self.num_classes = num_classes
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def update(self, pred, target):
        p = pred.flatten().cpu().numpy()
        t = target.flatten().cpu().numpy()
        valid = (t >= 0) & (t < self.num_classes)
        n = self.num_classes
        self.matrix += np.bincount(n * t[valid] + p[valid], minlength=n ** 2).reshape(n, n)

    def iou_per_class(self):
        inter = np.diag(self.matrix)
        union = self.matrix.sum(1) + self.matrix.sum(0) - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(union > 0, inter / union, np.nan)

    def mean_iou(self):
        return float(np.nanmean(self.iou_per_class()))

    def pixel_accuracy(self):
        return float(np.diag(self.matrix).sum() / max(self.matrix.sum(), 1))


def per_class_report(confusion):
    tp = np.diag(confusion).astype(float)
    fp = confusion.sum(0) - tp
    fn = confusion.sum(1) - tp
    with np.errstate(divide="ignore", invalid="ignore"):
        columns = {"IoU": tp / (tp + fp + fn), "Dice / F1": 2 * tp / (2 * tp + fp + fn),
                   "precision": tp / (tp + fp), "recall": tp / (tp + fn)}
    names = [C.CLASS_NAMES[i] for i in range(C.NUM_CLASSES)] if len(tp) == C.NUM_CLASSES else ["Background", "Car"]
    return pd.DataFrame(columns, index=names)


def predict_logits(model, x):
    with torch.amp.autocast("cuda") if C.DEVICE.type == "cuda" else nullcontext():
        out = model(x.to(C.DEVICE, non_blocking=True))["out"]
    return out.float()


def _logits_at_label_size(model, x, y):
    out = predict_logits(model, x)
    if out.shape[-2:] != y.shape[-2:]:
        out = F.interpolate(out, size=y.shape[-2:], mode="bilinear", align_corners=False)
    return out


@torch.no_grad()
def evaluate(model, loader, loss_fn=None):
    """Dataset-level IoU. The car is always the last class, so car_iou also works for car-vs-background
    models; object_iou is the mean of car and ball IoU."""
    model.eval()
    confusion = None
    total_loss, n = 0.0, 0
    for x, y in loader:
        y = y.to(C.DEVICE, non_blocking=True)
        out = _logits_at_label_size(model, x, y)
        if confusion is None:
            confusion = ConfusionMatrix(out.shape[1])
        if loss_fn is not None:
            total_loss += loss_fn(out, y).item() * x.size(0)
            n += x.size(0)
        confusion.update(out.argmax(1), y)
    iou = confusion.iou_per_class()
    return {
        "miou": confusion.mean_iou(),
        "car_iou": float(iou[-1]),
        "ball_iou": float(iou[C.BALL_CLASS]) if confusion.num_classes == C.NUM_CLASSES else float("nan"),
        "car_dice": float(per_class_report(confusion.matrix)["Dice / F1"].iloc[-1]),
        "object_iou": float(np.nanmean(iou[1:])),
        "background_iou": float(iou[0]),
        "pixel_acc": confusion.pixel_accuracy(),
        "per_class": iou.tolist(),
        "confusion": confusion.matrix,
        "loss": (total_loss / n) if n else None,
    }


@torch.no_grad()
def predict_class_maps(model, pairs, resolution):
    model.eval()
    dataset = SegmentationDataset(pairs, resolution)
    return [predict_logits(model, dataset[i][0].unsqueeze(0)).argmax(1)[0].cpu().numpy() for i in range(len(dataset))]


@torch.no_grad()
def per_frame_confusion_matrices(model, loader):
    model.eval()
    matrices = []
    for x, y in loader:
        out = _logits_at_label_size(model, x, y)
        for pred, target in zip(out.argmax(1).cpu(), y):
            frame = ConfusionMatrix(out.shape[1])
            frame.update(pred, target)
            matrices.append(frame.matrix)
    return np.stack(matrices)


SIZE_GROUPS = (("far", 0.0, 0.001), ("middle", 0.001, 0.01), ("near", 0.01, 1.0))
FOUND_SHARE = 0.5


def size_group(area_share):
    return next(name for name, low, high in SIZE_GROUPS if low <= area_share < high or high == 1.0)


@torch.no_grad()
def objects_found_by_size(model, loader):
    """One row per labelled object (connected region of one class): its size group by share of the frame and
    whether at least FOUND_SHARE of its pixels are predicted as its class."""
    model.eval()
    rows = []
    for x, y in loader:
        pred = _logits_at_label_size(model, x, y).argmax(1).cpu().numpy()
        for frame_pred, frame_truth in zip(pred, y.numpy()):
            for cls in (C.BALL_CLASS, C.CAR_CLASS):
                regions, n = ndi.label(frame_truth == cls)
                if n == 0:
                    continue
                areas = np.bincount(regions.ravel())[1:]
                hits = np.bincount(regions.ravel(), weights=(frame_pred == cls).ravel())[1:]
                for area, hit in zip(areas, hits):
                    share = area / frame_truth.size
                    rows.append({"class": C.CLASS_NAMES[cls], "size": size_group(share), "area_share": share,
                                 "found": hit / area >= FOUND_SHARE})
    return pd.DataFrame(rows)


def found_rate_table(objects):
    order = [name for name, _, _ in SIZE_GROUPS]
    table = objects.pivot_table(index="class", columns="size", values="found", aggfunc="mean").reindex(columns=order)
    counts = objects.pivot_table(index="class", columns="size", values="found", aggfunc="size").reindex(columns=order)
    return table, counts


def far_object_recall(objects):
    far = objects[objects["size"] == "far"]
    return float(far["found"].mean()) if len(far) else float("nan")


def _iou_from_confusion(confusion, cls):
    inter = confusion[cls, cls]
    union = confusion[cls, :].sum() + confusion[:, cls].sum() - inter
    return inter / union if union else np.nan


def bootstrap_iou(frame_confusions, cls, n_resamples=2000, seed=0, reference_confusions=None, reference_cls=None):
    """IoU with a 95% percentile interval over frames; with reference_confusions the paired difference."""
    rng = np.random.default_rng(seed)

    def statistic(idx):
        value = _iou_from_confusion(frame_confusions[idx].sum(0), cls)
        if reference_confusions is not None:
            value -= _iou_from_confusion(reference_confusions[idx].sum(0), reference_cls)
        return value

    all_frames = np.arange(len(frame_confusions))
    resampled = np.array([statistic(rng.choice(all_frames, len(all_frames))) for _ in range(n_resamples)])
    low, high = np.nanpercentile(resampled, [2.5, 97.5])
    return {"estimate": float(statistic(all_frames)), "ci_low": float(low), "ci_high": float(high)}


def iou_with_repainted_cars(model, pairs, cfg, paints=tuple(TEST_PAINTS)):
    """Car and ball IoU with every car in the frames repainted in one of the TEST_PAINTS."""
    rows = []
    for paint in paints:
        m = evaluate(model, make_eval_loader(pairs, cfg, car_paint=paint))
        rows.append({"paint": paint, "car_iou": m["car_iou"], "ball_iou": m["ball_iou"]})
    return pd.DataFrame(rows)


def iou_with_rotated_cars(model, pairs, cfg, angles=TEST_ROTATIONS):
    """Car and ball IoU with a copy of the largest complete car pasted rotated by each of the angles, on the
    frames that have such a car."""
    shares = largest_complete_car_share(pairs, cfg.resolution)
    pairs = [pair for pair, share in zip(pairs, shares) if share > 0]
    rows = []
    for angle in angles:
        m = evaluate(model, make_eval_loader(pairs, cfg, car_rotation=angle))
        rows.append({"angle": angle, "car_iou": m["car_iou"], "ball_iou": m["ball_iou"]})
    return pd.DataFrame(rows)


def measure_train_memory(model, resolution, batch_size=2):
    """Peak GPU memory in MB of one full training step (forward incl. auxiliary head, backward, AdamW update);
    NaN on CPU, inf if it does not fit."""
    if C.DEVICE.type != "cuda":
        return float("nan")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters())
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        x = torch.randn(batch_size, 3, *resolution, device=C.DEVICE)
        with torch.amp.autocast("cuda"):
            out = model(x)
            loss = sum(v.float().mean() for v in out.values())
        loss.backward()
        optimizer.step()
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
    except torch.cuda.OutOfMemoryError:
        peak = float("inf")
    optimizer.zero_grad(set_to_none=True)
    del optimizer
    torch.cuda.empty_cache()
    return peak


@torch.no_grad()
def measure_fps(model, resolution, n_iter=30, warmup=15, batch_size=1):
    model.eval()
    x = torch.randn(batch_size, 3, *resolution)
    for _ in range(warmup):
        predict_logits(model, x)
    if C.DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n_iter):
        predict_logits(model, x)
    if C.DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return n_iter * batch_size / (time.perf_counter() - start)
