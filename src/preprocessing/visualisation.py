from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from PIL import Image

from .labels import BALL, CAR, LABEL_COLORS, build_label

CLASS_LEGEND = [Patch(color=LABEL_COLORS[BALL] / 255, label="ball"), Patch(color=LABEL_COLORS[CAR] / 255, label="car")]


def _overlay(rgb, label, alpha=0.55):
    out = rgb.astype(np.float32).copy()
    for cls in (BALL, CAR):
        region = label == cls
        out[region] = alpha * LABEL_COLORS[cls] + (1 - alpha) * out[region]
    return out.astype(np.uint8)


def _detection_title(info):
    if not info["found"]:
        return "no ball found"
    return f"ball: {info['shape']}, outline on shape {info['inliers']:.2f}, visible {info['visible']:.2f}"


def plot_label_samples(rgb_dir, mask_dir, frames):
    """Game frame, mask render, label and overlay for the given frame numbers."""
    frames = [f for f in frames if (Path(rgb_dir) / f"RL_RGB_{f}.png").exists()]
    if not frames:
        print("None of these frames exist.")
        return
    fig, axes = plt.subplots(len(frames), 4, figsize=(18, 2.7 * len(frames)), squeeze=False)
    for row, frame in zip(axes, frames):
        rgb = np.array(Image.open(Path(rgb_dir) / f"RL_RGB_{frame}.png").convert("RGB"))
        mask_render = np.array(Image.open(Path(mask_dir) / f"RL_MASK_{frame}.png").convert("RGB"))
        label, info = build_label(mask_render, rgb, return_info=True)
        panels = [(rgb, f"game frame {frame}"), (mask_render, "mask render"), (LABEL_COLORS[label], _detection_title(info)),
                  (_overlay(rgb, label), "label on frame")]
        for ax, (image, title) in zip(row, panels):
            ax.imshow(image)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.legend(handles=CLASS_LEGEND, loc="upper right", ncol=2)
    fig.suptitle("Generated labels (green = ball, red = car)")
    fig.tight_layout()
    plt.show()


def plot_ball_detection_summary(diagnostics):
    found = diagnostics[diagnostics["ball_found"]]
    outcome = diagnostics["shape"].fillna("no ball").value_counts()
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.8))
    axes[0].bar(outcome.index, outcome.values, color=["#56b4e9", "#e69f00", "#999999"][: len(outcome)])
    axes[0].set(title="Ball detection per frame", xlabel="fitted shape", ylabel="number of frames")
    axes[1].hist(found["radius_px"], bins=30, color="#009e73")
    axes[1].set(title="Ball size", xlabel="radius of the fitted shape [px at 1440p]", ylabel="number of frames")
    axes[2].scatter(found["inliers"], found["visible"], s=12, color="#0072b2")
    axes[2].set(title="Fit quality", xlabel="share of the ball outline on the fitted shape",
                ylabel="visible share of the ball")
    fig.tight_layout()
    plt.show()
