import json
from dataclasses import asdict, is_dataclass

import numpy as np
import pandas as pd

from . import config as C

RESULTS_FILE = C.ARTIFACTS / "results.csv"
DECISIONS_FILE = C.ARTIFACTS / "decisions.json"
COLUMNS = ["stage", "name", "split", "n_runs", "object_iou", "object_iou_std", "car_iou", "car_iou_std",
           "ball_iou", "ball_iou_std", "miou", "pixel_acc"]


def _as_float(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)


def log_result(stage, name, split, scores, n_runs=1):
    """Add or replace the row (stage, name, split). scores: output of metrics.evaluate or a mean/std row."""
    C.ARTIFACTS.mkdir(exist_ok=True)
    value = lambda k: _as_float(scores.get(k, scores.get(f"{k}_mean")))
    row = {"stage": stage, "name": name, "split": split, "n_runs": n_runs,
           "object_iou": value("object_iou"), "object_iou_std": _as_float(scores.get("object_iou_std")),
           "car_iou": value("car_iou"), "car_iou_std": _as_float(scores.get("car_iou_std")),
           "ball_iou": value("ball_iou"), "ball_iou_std": _as_float(scores.get("ball_iou_std")),
           "miou": value("miou"), "pixel_acc": value("pixel_acc")}
    table = load_results().reindex(columns=COLUMNS)
    if len(table):
        table = table[~((table.stage == stage) & (table.name == name) & (table.split == split))]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)[COLUMNS]
    table.to_csv(RESULTS_FILE, index=False)
    return table


def load_results():
    return pd.read_csv(RESULTS_FILE) if RESULTS_FILE.exists() else pd.DataFrame(columns=COLUMNS)


def save_seed_runs(name, runs):
    C.SEED_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(C.SEED_RUNS_DIR / f"{name}.csv", index=False)


def load_seed_runs(name):
    path = C.SEED_RUNS_DIR / f"{name}.csv"
    return pd.read_csv(path) if path.exists() else None


def save_json(name, data):
    C.ARTIFACTS.mkdir(exist_ok=True)
    (C.ARTIFACTS / f"{name}.json").write_text(json.dumps(data, indent=1, default=float))


def load_json(name, default=None):
    path = C.ARTIFACTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else default


def save_decision(key, value):
    C.ARTIFACTS.mkdir(exist_ok=True)
    decisions = json.loads(DECISIONS_FILE.read_text()) if DECISIONS_FILE.exists() else {}
    decisions[key] = asdict(value) if is_dataclass(value) else value
    DECISIONS_FILE.write_text(json.dumps(decisions, indent=1))


def load_decision(key, default=None):
    if not DECISIONS_FILE.exists():
        return default
    return json.loads(DECISIONS_FILE.read_text()).get(key, default)


def load_config_decision(key, default=None):
    saved = load_decision(key)
    if saved is None:
        return default
    return C.TrainConfig(**{**saved, "resolution": tuple(saved["resolution"])})
