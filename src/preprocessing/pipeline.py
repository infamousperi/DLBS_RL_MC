import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from .labels import BALL, CAR, LABEL_COLORS, build_label

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _index_after_prefix(path, prefix):
    match = re.match(rf"^{prefix}(\d+)", path.name)
    return int(match.group(1)) if match else 0


def rename_new_screenshots(rgb_dir, mask_dir):
    """Renames screenshots that are not yet named RL_RGB_<n> / RL_MASK_<n>, continuing the numbering."""
    rgb_dir, mask_dir = Path(rgb_dir), Path(mask_dir)
    images = lambda folder: [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
    last_index = max([_index_after_prefix(f, "RL_RGB_") for f in images(rgb_dir)]
                     + [_index_after_prefix(f, "RL_MASK_") for f in images(mask_dir)] + [0])
    new_rgb = sorted(f for f in images(rgb_dir) if not f.name.startswith("RL_RGB_"))
    new_mask = sorted(f for f in images(mask_dir) if not f.name.startswith("RL_MASK_"))
    if not new_rgb and not new_mask:
        print("No new screenshots to rename.")
        return
    if len(new_rgb) != len(new_mask):
        print(f"Warning: {len(new_rgb)} new RGB and {len(new_mask)} new mask screenshots; "
              f"renaming the first {min(len(new_rgb), len(new_mask))} pairs.")
    for i, (rgb, mask) in enumerate(zip(new_rgb, new_mask), start=last_index + 1):
        rgb.rename(rgb_dir / f"RL_RGB_{i}{rgb.suffix.lower()}")
        mask.rename(mask_dir / f"RL_MASK_{i}{mask.suffix.lower()}")
    print(f"Renamed {min(len(new_rgb), len(new_mask))} pairs, starting at index {last_index + 1}.")


def screenshot_pairs(rgb_dir, mask_dir):
    """(frame number, RGB path, mask render path) for every frame with both screenshots."""
    rgb_by_frame = {m.group(1): p for p in Path(rgb_dir).iterdir() if (m := re.match(r"RL_RGB_(.+)\.png", p.name))}
    pairs = [(m.group(1), rgb_by_frame[m.group(1)], p) for p in Path(mask_dir).iterdir()
             if (m := re.match(r"RL_MASK_(.+)\.png", p.name)) and m.group(1) in rgb_by_frame]
    return sorted(pairs, key=lambda t: (len(t[0]), t[0]))


def _label_one_frame(job):
    frame, rgb_path, mask_path, label_dir, colored_dir = job
    rgb = np.array(Image.open(rgb_path).convert("RGB"))
    mask_render = np.array(Image.open(mask_path).convert("RGB"))
    if mask_render.shape != rgb.shape:
        return {"frame": frame, "error": f"size mismatch: rgb {rgb.shape[1::-1]} vs mask {mask_render.shape[1::-1]}"}
    label, info = build_label(mask_render, rgb, return_info=True)
    Image.fromarray(label).save(label_dir / f"RL_LABEL_{frame}.png")
    Image.fromarray(LABEL_COLORS[label]).save(colored_dir / f"RL_LABEL_{frame}.png")
    row = {"frame": frame, "ball_found": info["found"], "shape": info.get("shape"), "method": info.get("method"),
           "green_gain": info.get("change_level"), "ball_px": int((label == BALL).sum()),
           "car_px": int((label == CAR).sum()), "green_px": info["green_px"]}
    for key in ("inliers", "fill", "visible", "bg_frac", "score"):
        row[key] = info.get(key)
    if "axes" in info:
        row["radius_px"] = info["axes"][1]
    return row


def build_all_labels(rgb_dir, mask_dir, label_dir, colored_dir, workers=None):
    """Writes class-index labels to label_dir and coloured labels to colored_dir; returns one row per frame."""
    label_dir, colored_dir = Path(label_dir), Path(colored_dir)
    label_dir.mkdir(parents=True, exist_ok=True)
    colored_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(frame, rgb, mask, label_dir, colored_dir) for frame, rgb, mask in screenshot_pairs(rgb_dir, mask_dir)]
    workers = workers or max(1, min(8, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(_label_one_frame, jobs, chunksize=4), total=len(jobs), desc="labels"))
    return pd.DataFrame(rows)
