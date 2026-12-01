import math
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from scipy import stats
from tqdm.auto import tqdm

from . import config as C
from .data import make_eval_loader, make_train_val_test_loaders
from .losses import build_loss, compute_class_weights
from .metrics import evaluate, far_object_recall, iou_with_repainted_cars, measure_train_memory, objects_found_by_size
from .model import build_model, uses_aux_head
from .reproducibility import make_gpu_training_reproducible

HISTORY_KEYS = ("train_loss", "val_loss", "val_miou", "val_car_iou", "val_ball_iou", "val_object_iou",
                "train_miou", "train_car_iou", "time_compute_s", "time_data_s", "time_eval_s")

_batch_size_that_fits = {}


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def config_at_resolution(cfg, resolution, effective_batch=None):
    """Same effective batch size at another resolution: fewer frames per step, more accumulation steps.
    At least 2 frames per step, because BatchNorm after global pooling needs two samples."""
    effective = effective_batch or cfg.batch_size * cfg.grad_accum_steps
    factor = math.ceil(resolution[0] * resolution[1] / (360 * 640))
    per_step = max(2, effective // factor)
    return replace(cfg, resolution=tuple(resolution), batch_size=per_step,
                   grad_accum_steps=math.ceil(effective / per_step))


def fit_batch_to_gpu_memory(cfg):
    """Largest frames-per-step (up to the effective batch size) whose full training step fits into
    C.GPU_MEMORY_SHARE of the GPU. While probing, PyTorch may not use more than that share, so a batch that is
    too large fails at once instead of spilling into shared system memory."""
    if C.DEVICE.type != "cuda":
        return cfg
    effective = cfg.batch_size * cfg.grad_accum_steps
    key = (cfg.arch, tuple(cfg.resolution), cfg.num_classes, cfg.aux_loss)
    if key not in _batch_size_that_fits:
        limit_mb = C.GPU_MEMORY_SHARE * torch.cuda.get_device_properties(0).total_memory / 2 ** 20
        torch.cuda.set_per_process_memory_fraction(C.GPU_MEMORY_SHARE)
        probe = build_model(replace(cfg, pretrained=False))
        per_step = 2 ** int(np.log2(max(2, effective)))
        while per_step > 2 and measure_train_memory(probe, cfg.resolution, per_step) > limit_mb:
            per_step //= 2
        _batch_size_that_fits[key] = per_step
        del probe
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(C.MAX_GPU_MEMORY_SHARE)
    per_step = max(2, min(_batch_size_that_fits[key], effective))
    return replace(cfg, batch_size=per_step, grad_accum_steps=max(1, round(effective / per_step)))


def describe_run(cfg, desc):
    return (f"{desc}: {cfg.arch} at {cfg.resolution[0]}p, {cfg.batch_size} frames per step x "
            f"{cfg.grad_accum_steps} accumulation steps (effective batch {cfg.batch_size * cfg.grad_accum_steps}), "
            f"up to {cfg.epochs} epochs, patience {cfg.patience}")


def train_model(cfg, splits=None, class_weights=None, loaders=None, track_train=False, verbose=True,
                progress=True, desc="training"):
    """AdamW with early stopping on cfg.selection_metric; returns the best epoch's model, the history
    and the best score. track_train also scores the un-augmented training frames after each epoch."""
    if C.DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    if loaders is None:
        cfg = fit_batch_to_gpu_memory(cfg)
    if verbose or progress:
        print(describe_run(cfg, desc))
    seed_everything(cfg.seed)
    train_loader, val_loader, _ = loaders or make_train_val_test_loaders(cfg, splits)
    if class_weights is None:
        class_weights, _ = compute_class_weights(train_loader.dataset.pairs, cfg.resolution, cfg.num_classes)

    model = build_model(cfg)
    loss_fn = build_loss(cfg, class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs) if cfg.lr_schedule == "cosine" else None
    train_scoring = make_eval_loader(train_loader.dataset.pairs, cfg) if track_train else None
    use_amp = cfg.amp and C.DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    aux = uses_aux_head(cfg)

    history = {k: [] for k in HISTORY_KEYS}
    best_score, best_state, epochs_without_gain = -1.0, None, 0
    epoch_bar = tqdm(range(cfg.epochs), desc=desc, unit="epoch", disable=verbose or not progress)
    for epoch in epoch_bar:
        epoch_start = time.perf_counter()
        model.train()
        loss_sum, seen = 0.0, 0
        optimizer.zero_grad(set_to_none=True)
        batch_bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{cfg.epochs}", unit="step", leave=False,
                         disable=not (verbose or progress))
        data_time = compute_time = 0.0
        mark = time.perf_counter()
        for step, (x, y) in enumerate(batch_bar):
            step_start = time.perf_counter()
            data_time += step_start - mark
            x = x.to(C.DEVICE, non_blocking=True)
            y = y.to(C.DEVICE, non_blocking=True)
            with torch.amp.autocast("cuda") if use_amp else nullcontext():
                out = model(x)
                loss = loss_fn(out["out"], y)
                if aux:
                    loss = loss + cfg.aux_weight * loss_fn(out["aux"], y)
                loss = loss / cfg.grad_accum_steps
            scaler.scale(loss).backward()
            if (step + 1) % cfg.grad_accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.item() * cfg.grad_accum_steps * x.size(0)
            seen += x.size(0)
            batch_bar.set_postfix({"loss": f"{loss_sum / seen:.4f}"})
            mark = time.perf_counter()
            compute_time += mark - step_start
        if scheduler is not None:
            scheduler.step()

        eval_start = time.perf_counter()
        val = evaluate(model, val_loader, loss_fn)
        if train_scoring is not None:
            train_scores = evaluate(model, train_scoring)
            history["train_miou"].append(train_scores["miou"])
            history["train_car_iou"].append(train_scores["car_iou"])
        history["time_compute_s"].append(compute_time)
        history["time_data_s"].append(data_time)
        history["time_eval_s"].append(time.perf_counter() - eval_start)
        history["train_loss"].append(loss_sum / seen)
        history["val_loss"].append(val["loss"])
        history["val_miou"].append(val["miou"])
        history["val_car_iou"].append(val["car_iou"])
        history["val_ball_iou"].append(val["ball_iou"])
        history["val_object_iou"].append(val["object_iou"])
        if verbose:
            print(f"  epoch {epoch + 1:>2}: train loss {loss_sum / seen:.4f} | val loss {val['loss']:.4f} | "
                  f"val car IoU {val['car_iou']:.4f} | val ball IoU {val['ball_iou']:.4f} | "
                  f"{compute_time:.1f}s training, {data_time:.1f}s data, {history['time_eval_s'][-1]:.1f}s scoring")

        score = val[cfg.selection_metric]
        if score > best_score:
            best_score, epochs_without_gain = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_without_gain += 1
        epoch_bar.set_postfix({"loss": f"{loss_sum / seen:.3f}", "val car": f"{val['car_iou']:.3f}",
                               "val ball": f"{val['ball_iou']:.3f}", "best": f"{best_score:.3f}",
                               "s/epoch": f"{time.perf_counter() - epoch_start:.1f}"})
        if epochs_without_gain >= cfg.patience:
            if verbose:
                print(f"  early stop at epoch {epoch + 1}")
            break

    epoch_bar.close()
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_score


def train_with_seeds(cfg, splits, seeds=(0, 1, 2), class_weights=None, repainted_cars=False, score_train=False,
                     on_model=None, score_pairs=None, far_objects=False, verbose=False):
    """One row of validation scores per seed. score_pairs scores other frames than the early-stopping
    ones; on_model(seed, model, cfg, history) runs before each model is freed."""
    rows = []
    for i, seed in enumerate(seeds):
        run_cfg = replace(cfg, seed=seed)
        model, history, _ = train_model(run_cfg, splits=splits, class_weights=class_weights, verbose=verbose,
                                        desc=f"seed {seed} ({i + 1}/{len(seeds)})")
        scored_pairs = score_pairs if score_pairs is not None else splits["val"]
        val_loader = make_eval_loader(scored_pairs, run_cfg)
        val = evaluate(model, val_loader)
        row = {"seed": seed, "miou": val["miou"], "object_iou": val["object_iou"], "car_iou": val["car_iou"],
               "ball_iou": val["ball_iou"], "epochs_run": len(history["train_loss"])}
        if score_train:
            train = evaluate(model, make_eval_loader(splits["train"], run_cfg))
            row.update({"train_miou": train["miou"], "train_car_iou": train["car_iou"],
                        "train_ball_iou": train["ball_iou"]})
        if far_objects:
            objects = objects_found_by_size(model, val_loader)
            row["far_object_recall"] = far_object_recall(objects)
            row["far_car_recall"] = far_object_recall(objects[objects["class"] == "Car"])
            row["far_ball_recall"] = far_object_recall(objects[objects["class"] == "Ball"])
        if repainted_cars:
            repainted = iou_with_repainted_cars(model, scored_pairs, run_cfg)
            row["repainted_car_iou"] = float(repainted["car_iou"].mean())
        if on_model is not None:
            on_model(seed, model, run_cfg, history)
        rows.append(row)
        del model
        if C.DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def mean_std_table(runs, metrics=("object_iou", "car_iou", "ball_iou", "miou")):
    """{name: per-seed DataFrame} -> one row per name with <metric>_mean and <metric>_std."""
    rows = {}
    for name, df in runs.items():
        rows[name] = {}
        for metric in metrics:
            if metric in df:
                rows[name][f"{metric}_mean"] = df[metric].mean()
                rows[name][f"{metric}_std"] = df[metric].std(ddof=1)
    return pd.DataFrame(rows).T


def paired_ttest(runs_a, runs_b, metric="car_iou"):
    merged = runs_a[["seed", metric]].merge(runs_b[["seed", metric]], on="seed", suffixes=("_a", "_b"))
    t, p = stats.ttest_rel(merged[f"{metric}_a"], merged[f"{metric}_b"])
    return float(t), float(p)


def holm_bonferroni(p_values):
    """Holm-adjusted p-values in input order; NaN p-values stay NaN and are not counted as tests."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)
    valid = np.flatnonzero(~np.isnan(p_values))
    order = valid[np.argsort(p_values[valid])]
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min((len(order) - rank) * p_values[idx], 1.0))
        adjusted[idx] = running_max
    return adjusted


def paired_tests_vs_reference(runs, reference, metrics=("object_iou", "car_iou", "ball_iou")):
    """Paired t-tests (matched by seed) of every configuration against the reference, Holm-corrected."""
    rows, p_values = [], []
    for name, df in runs.items():
        if name == reference:
            continue
        for metric in metrics:
            if metric not in df:
                continue
            t, p = paired_ttest(df, runs[reference], metric)
            rows.append({"comparison": f"{name} vs {reference}", "metric": metric,
                         "mean_diff": df[metric].mean() - runs[reference][metric].mean(), "t": t, "p_raw": p})
            p_values.append(p)
    table = pd.DataFrame(rows)
    table["p_holm"] = holm_bonferroni(p_values)
    table["significant_0.05"] = table["p_holm"] < 0.05
    return table


def non_inferiority_vs_best(runs, best, metric="object_iou", margin=0.01, confidence=0.95):
    """One-sided paired test of every configuration against the best (runs matched by seed): the shortfall
    best - candidate has a confidence upper bound; below the margin the candidate is shown to be at most
    `margin` worse than the best."""
    rows = []
    for name, df in runs.items():
        merged = runs[best][["seed", metric]].merge(df[["seed", metric]], on="seed", suffixes=("_best", "_other"))
        shortfall = merged[f"{metric}_best"] - merged[f"{metric}_other"]
        n = len(shortfall)
        spread = stats.t.ppf(confidence, n - 1) * shortfall.std(ddof=1) / np.sqrt(n) if n > 1 else np.inf
        upper = shortfall.mean() + spread if name != best else 0.0
        rows.append({"model": name, "mean_shortfall": shortfall.mean(), f"upper_{confidence:.0%}": upper,
                     "within_margin": upper < margin})
    return pd.DataFrame(rows).set_index("model")


def save_checkpoint(model, cfg, path, metrics=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": asdict(cfg), "metrics": metrics or {}}, path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location=C.DEVICE, weights_only=False)
    cfg = C.TrainConfig(**{**checkpoint["cfg"], "resolution": tuple(checkpoint["cfg"]["resolution"])})
    model = build_model(replace(cfg, pretrained=False))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, cfg, checkpoint.get("metrics", {})
