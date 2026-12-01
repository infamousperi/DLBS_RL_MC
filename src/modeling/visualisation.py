import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import ndimage as ndi
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from . import config as C
from .data import SegmentationDataset, frame_number
from .metrics import ConfusionMatrix, predict_logits

CLASS_CMAP = ListedColormap(C.CLASS_COLORS)
CLASS_LEGEND = [Patch(facecolor=C.CLASS_COLORS[i], label=C.CLASS_NAMES[i]) for i in range(C.NUM_CLASSES)]
METRIC_STYLE = {
    "object_iou": ("Object IoU (car + ball) / 2", "#7b52ab"),
    "car_iou": ("Car IoU", C.CLASS_COLORS[C.CAR_CLASS]),
    "ball_iou": ("Ball IoU", C.CLASS_COLORS[C.BALL_CLASS]),
    "miou": ("mIoU", "#4a78d6"),
    "repainted_car_iou": ("Car IoU, repainted cars", "#f4a259"),
    "rotated_car_iou": ("Car IoU, rotated cars", "#56b4e9"),
    "far_object_recall": ("Far objects found (< 0.1% of frame)", "#009e73"),
    "train_miou": ("mIoU on the training frames", "#b0b8c4"),
    "train_car_iou": ("Car IoU on the training frames", "#f2a19c"),
}
ERROR_COLORS = {"correct": "#56b4e9", "missed": "#f0e442", "false alarm": "#cc79a7", "wrong class": "#e69f00"}
ERROR_LEGEND = [Patch(facecolor=c, label=n) for n, c in ERROR_COLORS.items()]


def _hex_to_rgb(colour):
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def save_figure(fig, name):
    C.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURE_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig


def to_display_image(x):
    mean = torch.tensor(C.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(C.IMAGENET_STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def overlay_labels(rgb, label, alpha=0.5):
    out = rgb.copy()
    for cls in (C.BALL_CLASS, C.CAR_CLASS):
        region = label == cls
        out[region] = (1 - alpha) * out[region] + alpha * _hex_to_rgb(C.CLASS_COLORS[cls])
    return out


def outline_labels(rgb, label, thickness=3):
    """Image with the outline of every ball and car region drawn in its class colour; the inside stays visible."""
    out = rgb.copy()
    for cls in (C.CAR_CLASS, C.BALL_CLASS):
        region = label == cls
        outline = ndi.binary_dilation(region, iterations=thickness) & ~region
        out[outline] = _hex_to_rgb(C.CLASS_COLORS[cls])
    return out


def plot_class_distribution(shares):
    names = [C.CLASS_NAMES[i] for i in range(C.NUM_CLASSES)]
    percent = np.array(shares) * 100
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, percent, color=C.CLASS_COLORS)
    ax.set_yscale("log")
    ax.set_xlabel("Class")
    ax.set_ylabel("Share of pixels (%), log scale")
    ax.set_title("Pixel-level class distribution (train split)")
    for i, v in enumerate(percent):
        ax.text(i, v, f"{v:.2f}%", ha="center", va="bottom", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    return fig


def plot_training_history(history, title="Training history", target=0.80):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(epochs, history["train_loss"], lw=2, label="train loss")
    ax[0].plot(epochs, history["val_loss"], lw=2, ls="--", label="validation loss")
    ax[0].set_title(f"{title}: loss")
    ax[0].set_ylabel("Loss")
    ax[1].plot(epochs, history["val_miou"], marker="o", ms=3, label="val mIoU")
    ax[1].plot(epochs, history["val_car_iou"], marker="s", ms=3, color=C.CLASS_COLORS[C.CAR_CLASS], label="val car IoU")
    if not np.all(np.isnan(history["val_ball_iou"])):
        ax[1].plot(epochs, history["val_ball_iou"], marker="^", ms=3, color=C.CLASS_COLORS[C.BALL_CLASS],
                   label="val ball IoU")
    ax[1].axhline(target, color="black", ls="--", lw=1, label=f"H1 target ({target:.2f})")
    ax[1].set_title(f"{title}: validation IoU")
    ax[1].set_ylabel("IoU")
    for a in ax:
        a.set_xlabel("Epoch")
        a.grid(alpha=0.4)
        a.legend(fontsize=8)
    plt.tight_layout()
    return fig


def plot_overfit_steps(histories, title="Overfitting one change at a time"):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    for name, h in histories.items():
        epochs = range(1, len(h["train_loss"]) + 1)
        ax[0].plot(epochs, h["train_loss"], lw=2, label=name)
        ax[1].plot(epochs, h["train_miou"], lw=2, label=name)
        ax[2].plot(epochs, h["val_object_iou"], lw=2, label=name)
    ax[0].set_yscale("log")
    panels = [("Training loss (log scale)", "Training loss"), ("mIoU on the training frames", "Fit of the training frames"),
              ("Validation object IoU (car + ball) / 2", "Generalisation to validation frames")]
    for a, (ylabel, panel_title) in zip(ax, panels):
        a.set_xlabel("Epoch")
        a.set_ylabel(ylabel)
        a.set_title(panel_title)
        a.grid(alpha=0.4)
    ax[2].legend(fontsize=8, loc="lower right")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    return fig


def plot_metric_bars(summary, metrics=("car_iou", "ball_iou"), title="", xlabel="Configuration", ylim=None,
                     target=0.80, ylabel="Validation IoU (mean +/- std over seeds)"):
    names = list(summary.index)
    x = np.arange(len(names))
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(8, 1.8 * len(names)), 5))
    for k, metric in enumerate(metrics):
        label, colour = METRIC_STYLE[metric]
        ax.bar(x + (k - (len(metrics) - 1) / 2) * width, summary[f"{metric}_mean"], width,
               yerr=summary[f"{metric}_std"], capsize=4, label=label, color=colour)
    if target is not None:
        ax.axhline(target, color="black", ls="--", lw=1, label=f"H1 target ({target:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.4)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    plt.tight_layout()
    return fig


def plot_confusion(confusion, title="Confusion matrix (row-normalised)"):
    names = [C.CLASS_NAMES[i] for i in range(confusion.shape[0])]
    normalised = confusion / np.maximum(confusion.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{normalised[i, j]:.3f}", ha="center", va="center",
                    color="white" if normalised[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Fraction of true-class pixels")
    plt.tight_layout()
    return fig


def error_map(rgb, truth, pred, alpha=0.75):
    truth, pred = np.asarray(truth), np.asarray(pred)
    grey = 0.35 * np.repeat(rgb.mean(-1, keepdims=True), 3, axis=-1)
    regions = {"correct": (truth > 0) & (pred == truth), "missed": (truth > 0) & (pred == 0),
               "false alarm": (truth == 0) & (pred > 0), "wrong class": (truth > 0) & (pred > 0) & (pred != truth)}
    out = grey.copy()
    for name, region in regions.items():
        out[region] = (1 - alpha) * grey[region] + alpha * _hex_to_rgb(ERROR_COLORS[name])
    return out, {k: int(v.sum()) for k, v in regions.items()}


@torch.no_grad()
def plot_best_and_worst_frames(model, pairs, resolution, k=2, split="test"):
    dataset = SegmentationDataset(pairs, resolution)
    model.eval()
    scored = []
    for i in range(len(dataset)):
        x, y = dataset[i]
        pred = predict_logits(model, x.unsqueeze(0)).argmax(1)[0].cpu()
        confusion = ConfusionMatrix()
        confusion.update(pred, y)
        scored.append((confusion.iou_per_class()[C.CAR_CLASS], x, y, pred))
    scored.sort(key=lambda s: np.nan_to_num(s[0], nan=-1))
    k = min(k, len(scored) // 2)
    picks = scored[:k] + scored[-k:]
    tags = ["worst"] * k + ["best"] * k

    fig, axes = plt.subplots(len(picks), 4, figsize=(17, 3.4 * len(picks)))
    for r, ((iou, x, y, pred), tag) in enumerate(zip(picks, tags)):
        rgb = to_display_image(x)
        errors, counts = error_map(rgb, y, pred)
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"Input frame ({tag})")
        axes[r, 1].imshow(y, cmap=CLASS_CMAP, vmin=0, vmax=2, interpolation="nearest")
        axes[r, 1].set_title("Ground truth")
        axes[r, 2].imshow(pred, cmap=CLASS_CMAP, vmin=0, vmax=2, interpolation="nearest")
        axes[r, 2].set_title(f"Prediction (car IoU = {iou:.3f})")
        axes[r, 3].imshow(errors)
        axes[r, 3].set_title(f"Errors: {counts['missed']} missed, {counts['false alarm']} false alarm px", fontsize=10)
        for a in axes[r]:
            a.axis("off")
    fig.legend(handles=CLASS_LEGEND + ERROR_LEGEND, loc="lower center", ncol=7, frameon=False,
               title="Class colours (columns 2-3)  |  error map colours (column 4)")
    fig.suptitle(f"{split.capitalize()} predictions: worst frames (top) and best frames (bottom)", fontsize=13)
    plt.tight_layout(rect=[0, 0.06, 1, 0.98])
    return fig


def _pixel_outcome_shares(confusion, cls):
    correct = confusion[cls, cls]
    missed = confusion[cls, 0]
    false_alarm = confusion[0, cls]
    wrong_class = confusion[cls, :].sum() - correct - missed + confusion[:, cls].sum() - correct - false_alarm
    total = correct + missed + false_alarm + wrong_class
    return np.array([correct, missed, false_alarm, wrong_class]) / total * 100


def plot_error_breakdown(confusions, title="Where the object pixels go (test set)"):
    """Pixels in ground truth or prediction of each object class split into correct (= IoU), missed,
    false alarm and wrong class. confusions: one matrix or {model name: matrix}."""
    confusions = confusions if isinstance(confusions, dict) else {"": confusions}
    names, shares = [], []
    for model_name, confusion in confusions.items():
        for cls in (C.BALL_CLASS, C.CAR_CLASS):
            names.append(f"{model_name}: {C.CLASS_NAMES[cls]}" if model_name else C.CLASS_NAMES[cls])
            shares.append(_pixel_outcome_shares(confusion, cls))
    shares = np.array(shares)
    fig, ax = plt.subplots(figsize=(12, 1.2 + 0.55 * len(names)))
    left = np.zeros(len(names))
    for j, outcome in enumerate(ERROR_COLORS):
        ax.barh(names, shares[:, j], left=left, color=ERROR_COLORS[outcome], label=outcome)
        for i, v in enumerate(shares[:, j]):
            if v >= 3:
                ax.text(left[i] + v / 2, i, f"{v:.1f}%", ha="center", va="center", fontweight="bold", fontsize=9)
        left += shares[:, j]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of pixels in ground truth OR prediction (%); 'correct' share = IoU")
    ax.set_ylabel("Model: class" if len(confusions) > 1 else "Class")
    ax.set_title(title)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, title="Pixel outcome")
    plt.tight_layout()
    return fig


def plot_error_maps_per_model(pairs, predictions, resolution, title="Error maps per model"):
    """predictions: {model name: list of class maps for pairs}."""
    dataset = SegmentationDataset(pairs, resolution)
    n_cols = 2 + len(predictions)
    fig, axes = plt.subplots(len(pairs), n_cols, figsize=(3.6 * n_cols, 3.2 * len(pairs)), squeeze=False)
    for r in range(len(pairs)):
        x, y = dataset[r]
        rgb = to_display_image(x)
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"Input ({pairs[r][0].stem})", fontsize=10)
        axes[r, 1].imshow(y, cmap=CLASS_CMAP, vmin=0, vmax=2, interpolation="nearest")
        axes[r, 1].set_title("Ground truth", fontsize=10)
        for c, (name, maps) in enumerate(predictions.items(), start=2):
            confusion = ConfusionMatrix()
            confusion.update(torch.as_tensor(maps[r]), y)
            axes[r, c].imshow(error_map(rgb, y, maps[r])[0])
            axes[r, c].set_title(f"{name}\ncar IoU {confusion.iou_per_class()[C.CAR_CLASS]:.3f}", fontsize=10)
        for a in axes[r]:
            a.axis("off")
    fig.legend(handles=CLASS_LEGEND + ERROR_LEGEND, loc="lower center", ncol=7, frameon=False,
               title="Class colours (ground truth)  |  error map colours (model columns)")
    fig.suptitle(title, fontsize=13)
    plt.tight_layout(rect=[0, 0.07, 1, 0.97])
    return fig


def plot_augmented_frames(pairs, resolution, augmentation, frames, n=4, seed=0):
    """Each row: one training frame and n random versions with the full augmentation, label outlines drawn."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    plain = SegmentationDataset(pairs, resolution)
    augmented = SegmentationDataset(pairs, resolution, train=True, augmentation=augmentation)
    fig, axes = plt.subplots(len(frames), n + 1, figsize=(3.6 * (n + 1), 2.4 * len(frames)), squeeze=False)
    for r, idx in enumerate(frames):
        x, y = plain[idx]
        axes[r, 0].imshow(outline_labels(to_display_image(x), y.numpy()))
        axes[r, 0].set_ylabel(f"frame {frame_number(pairs[idx][0])}", fontsize=10)
        axes[r, 0].set_title("original")
        for c in range(1, n + 1):
            x, y = augmented[idx]
            axes[r, c].imshow(outline_labels(to_display_image(x), y.numpy()))
            axes[r, c].set_title(f"#{c}")
        for a in axes[r]:
            a.set_xticks([])
            a.set_yticks([])
    fig.legend(handles=CLASS_LEGEND[1:], loc="lower center", ncol=2, frameon=False)
    fig.suptitle(f"Training frames (rows) with all augmentations: {augmentation}", fontsize=13)
    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    return fig


def plot_car_iou_by_condition(tables, condition, xlabel, title):
    """tables: {model name: DataFrame with columns `condition` and car_iou}; one group of bars per condition."""
    values = list(next(iter(tables.values()))[condition])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(tables)
    for i, (name, table) in enumerate(tables.items()):
        ax.bar(np.arange(len(values)) + (i - (len(tables) - 1) / 2) * width,
               table.set_index(condition).loc[values, "car_iou"], width, label=name)
    ax.set_xticks(np.arange(len(values)), [str(v) for v in values])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Car IoU")
    ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_found_by_size(found_rates, title="Objects found by size"):
    """found_rates: {model name: output of metrics.objects_found_by_size}."""
    from .metrics import SIZE_GROUPS
    groups = [name for name, _, _ in SIZE_GROUPS]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
    width = 0.8 / len(found_rates)
    for a, cls in zip(axes, ("Car", "Ball")):
        for k, (name, objects) in enumerate(found_rates.items()):
            subset = objects[objects["class"] == cls]
            rates = [subset.loc[subset["size"] == g, "found"].mean() for g in groups]
            a.bar(np.arange(len(groups)) + (k - (len(found_rates) - 1) / 2) * width, rates, width, label=name)
        counts = [int((objects[objects["class"] == cls]["size"] == g).sum()) for g in groups]
        a.set_xticks(range(len(groups)))
        a.set_xticklabels([f"{g}\n{lo * 100:g}-{hi * 100:g}% of frame\n(n={n})" for (g, lo, hi), n in zip(SIZE_GROUPS, counts)])
        a.set_xlabel("Object size (share of the frame)")
        a.set_title(f"{cls}")
        a.set_ylim(0, 1.05)
        a.grid(axis="y", alpha=0.4)
    axes[0].set_ylabel(f"Share of objects found (>= 50% of their pixels)")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    return fig
