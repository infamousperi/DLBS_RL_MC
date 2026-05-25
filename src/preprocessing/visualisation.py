import re
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from .labels import build_label, LABEL_BALL, LABEL_CAR, PALETTE


def visualize_samples(
    rgb_dir: str | Path,
    mask_dir: str | Path,
    num_plots: int = 3,
    rgb_pattern: str = r"RL_RGB_(.+)\.png",
    mask_pattern: str = r"RL_MASK_(.+)\.png",
    **build_kwargs,
) -> None:
    """Process and plot (RGB, Mask, Label, Overlay) as separate figures for visual inspection."""
    rgb_dir = Path(rgb_dir)
    mask_dir = Path(mask_dir)

    rgb_re = re.compile(rgb_pattern)
    mask_re = re.compile(mask_pattern)

    rgb_by_stem: dict[str, Path] = {}
    for p in sorted(rgb_dir.iterdir()):
        if not p.is_file():
            continue
        m = rgb_re.match(p.name)
        if m:
            rgb_by_stem[m.group(1)] = p

    matched_pairs = []
    for mask_path in sorted(mask_dir.iterdir()):
        if not mask_path.is_file():
            continue
        m = mask_re.match(mask_path.name)
        if m and m.group(1) in rgb_by_stem:
            matched_pairs.append((m.group(1), rgb_by_stem[m.group(1)], mask_path))

    matched_pairs = matched_pairs[:num_plots]

    if not matched_pairs:
        print("No matching image pairs found to visualize.")
        return

    for i, (stem, rgb_path, mask_path) in enumerate(matched_pairs):
        rgb = np.array(Image.open(rgb_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("RGB"))

        label = build_label(rgb, mask, **build_kwargs)
        colored_label = PALETTE[label]

        alpha = 0.5
        overlay = rgb.copy()
        for cls in (LABEL_BALL, LABEL_CAR):
            m = label == cls
            overlay[m] = (alpha * PALETTE[cls] + (1 - alpha) * overlay[m]).astype(
                np.uint8
            )

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        axes[0].imshow(rgb)
        axes[0].set_title(f"RGB ({stem})")
        axes[0].axis("off")

        axes[1].imshow(mask)
        axes[1].set_title("Raw Mask")
        axes[1].axis("off")

        axes[2].imshow(colored_label)
        axes[2].set_title("Generated Label")
        axes[2].axis("off")

        axes[3].imshow(overlay)
        axes[3].set_title("Overlay")
        axes[3].axis("off")

        plt.tight_layout()
        plt.show()
