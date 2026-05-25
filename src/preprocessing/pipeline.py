import re
from pathlib import Path
import numpy as np
from PIL import Image

from .labels import build_label, LABEL_BALL, LABEL_CAR, PALETTE


def process_directory(
    rgb_dir: str | Path,
    mask_dir: str | Path,
    out_dir: str | Path,
    rgb_pattern: str = r"RL_RGB_(.+)\.png",
    mask_pattern: str = r"RL_MASK_(.+)\.png",
    save_colored: bool = True,
    verbose: bool = True,
    **build_kwargs,
) -> None:
    """Build and save labels for every matching pair in two directories."""
    rgb_dir = Path(rgb_dir)
    mask_dir = Path(mask_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rgb_re = re.compile(rgb_pattern)
    mask_re = re.compile(mask_pattern)

    rgb_by_stem: dict[str, Path] = {}
    for p in sorted(rgb_dir.iterdir()):
        if not p.is_file():
            continue
        m = rgb_re.match(p.name)
        if m:
            rgb_by_stem[m.group(1)] = p

    processed_count = 0

    for mask_path in sorted(mask_dir.iterdir()):
        if not mask_path.is_file():
            continue

        m = mask_re.match(mask_path.name)
        if not m or m.group(1) not in rgb_by_stem:
            continue

        stem = m.group(1)
        rgb_path = rgb_by_stem[stem]

        try:
            rgb = np.array(Image.open(rgb_path).convert("RGB"))
            mask = np.array(Image.open(mask_path).convert("RGB"))

            if rgb.shape != mask.shape:
                raise ValueError(
                    f"shape mismatch: rgb {rgb.shape} vs mask {mask.shape}"
                )

            label = build_label(rgb, mask, **build_kwargs)

            if save_colored:
                output_image = PALETTE[label]
            else:
                output_image = label.astype(np.uint8)

            Image.fromarray(output_image).save(out_dir / f"{stem}.png")
            processed_count += 1

            if verbose:
                n_ball = int((label == LABEL_BALL).sum())
                n_car = int((label == LABEL_CAR).sum())
                print(f" {stem}: ball={n_ball:>6}px  car={n_car:>7}px")

        except Exception as e:
            if verbose:
                print(f" skip {stem}: {e}")

    if verbose:
        print(f"Processed {processed_count} pair(s) -> {out_dir}")
