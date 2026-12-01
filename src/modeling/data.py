import json
import os

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from scipy import ndimage as ndi
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode

from . import config as C

AUGMENTATION_PARTS = ("car_color", "copy_paste", "car_pose")
KEEP_ORIGINAL_PAINT, PAINT_BRIGHTNESS = 0.2, (0.12, 0.9)
TEST_PAINTS = {"black": (0.0, 0.0, 0.08), "white": (0.0, 0.0, 0.85), "red": (0.0, 1.0, 0.35),
               "yellow": (0.15, 1.0, 0.6), "green": (0.33, 1.0, 0.45), "blue": (0.62, 1.0, 0.3),
               "purple": (0.8, 1.0, 0.3)}
PASTE_PROBABILITY, MAX_PASTED_OBJECTS, DONOR_ATTEMPTS, PLACEMENT_ATTEMPTS = 0.5, 2, 5, 20
MIN_DONOR_SHARE, FAR_OBJECT_SHARE = 0.002, (0.0002, 0.001)
POSE_PROBABILITY, POSE_SCALE = 0.5, (0.7, 1.0)
TEST_ROTATIONS = (45, 90, 135, 180)


def parse_augmentation(spec):
    """'car_color+copy_paste' -> {'car_color', 'copy_paste'}; 'none' -> empty set."""
    parts = set() if spec in ("", "none") else set(spec.split("+"))
    unknown = parts - set(AUGMENTATION_PARTS)
    if unknown:
        raise ValueError(f"unknown augmentation parts: {unknown}")
    return parts


def join_augmentation(parts):
    ordered = [p for p in AUGMENTATION_PARTS if p in parts]
    return "+".join(ordered) if ordered else "none"


SMALL_BALL_AREA = int(np.pi * 8 ** 2)

_memory_cache = {}


def _cached_resize(path, size, resize):
    cache_file = C.CACHE_DIR / f"{size[0]}x{size[1]}" / f"{path.stem}.npy"
    if cache_file.exists() and cache_file.stat().st_mtime >= path.stat().st_mtime:
        return np.load(cache_file)
    array = np.asarray(resize())
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(f"{cache_file.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, array)
    try:
        os.replace(tmp, cache_file)
    except OSError:
        tmp.unlink(missing_ok=True)
    return array


def load_resized_pair(rgb_path, label_path, size, use_cache=True):
    key = (str(rgb_path), size)
    if use_cache and key in _memory_cache:
        return _memory_cache[key]
    rgb = Image.fromarray(_cached_resize(rgb_path, size, lambda: TF.resize(
        Image.open(rgb_path).convert("RGB"), size, interpolation=InterpolationMode.BILINEAR)))
    label = Image.fromarray(_cached_resize(label_path, size, lambda: TF.resize(
        Image.open(label_path).convert("L"), size, interpolation=InterpolationMode.NEAREST)))
    if use_cache:
        _memory_cache[key] = (rgb, label)
    return rgb, label


def load_label(label_path, size, use_cache=True):
    key = (str(label_path), size, "label")
    if use_cache and key in _memory_cache:
        return _memory_cache[key]
    label = Image.open(label_path).convert("L")
    if label.size != (size[1], size[0]):
        label = TF.resize(label, size, interpolation=InterpolationMode.NEAREST)
    array = np.array(label, dtype=np.uint8)
    if use_cache:
        _memory_cache[key] = array
    return array


def clear_memory_cache():
    _memory_cache.clear()


def image_label_pairs():
    pairs = []
    for label_path in sorted(C.LABEL_DIR.glob("RL_LABEL_*.png")):
        rgb_path = C.RGB_DIR / label_path.name.replace("RL_LABEL_", "RL_RGB_")
        if rgb_path.exists():
            pairs.append((rgb_path, label_path))
    return pairs


def frame_number(path):
    return int(path.stem.split("_")[-1])


def game_of_frame(path):
    n = frame_number(path)
    return next(game for game, (first, last) in C.GAMES.items() if first <= n <= last)


def load_splits():
    """Whole games per split (C.SPLIT_GAMES), stored in artifacts/splits.json."""
    pairs = image_label_pairs()
    by_name = {p[1].name: p for p in pairs}
    split_file = C.ARTIFACTS / "splits.json"
    if split_file.exists():
        names = json.loads(split_file.read_text())
        return {k: [by_name[n] for n in names[k] if n in by_name] for k in names}
    splits = {k: [p for p in pairs if game_of_frame(p[1]) in games] for k, games in C.SPLIT_GAMES.items()}
    C.ARTIFACTS.mkdir(exist_ok=True)
    split_file.write_text(json.dumps({k: [p[1].name for p in v] for k, v in splits.items()}, indent=1))
    return splits


def _sample_proportional_to_games(pairs, n, rng):
    by_game = {}
    for p in pairs:
        by_game.setdefault(game_of_frame(p[1]), []).append(p)
    exact = {g: n * len(v) / len(pairs) for g, v in by_game.items()}
    quota = {g: int(q) for g, q in exact.items()}
    for g in sorted(exact, key=lambda g: exact[g] - quota[g], reverse=True)[: n - sum(quota.values())]:
        quota[g] += 1
    picked = []
    for g, frames in sorted(by_game.items()):
        picked += [frames[i] for i in rng.permutation(len(frames))[: quota[g]]]
    return picked


def load_small_splits(n_train=100, seed=42):
    """n_train training frames and a validation subset with the train:validation ratio of the full
    split, stored in artifacts/splits_small_<n_train>.json. The test split is not reduced."""
    splits = load_splits()
    lookup = {k: {p[1].name: p for p in v} for k, v in splits.items()}
    split_file = C.ARTIFACTS / f"splits_small_{n_train}.json"
    if split_file.exists():
        names = json.loads(split_file.read_text())
    else:
        rng = np.random.default_rng(seed)
        train_idx = rng.permutation(len(splits["train"]))[: min(n_train, len(splits["train"]))]
        n_val = max(1, round(len(train_idx) * len(splits["val"]) / len(splits["train"])))
        names = {"train": sorted(splits["train"][i][1].name for i in train_idx),
                 "val": sorted(p[1].name for p in _sample_proportional_to_games(splits["val"], n_val, rng))}
        split_file.write_text(json.dumps(names, indent=1))
    small = {k: [lookup[k][name] for name in names[k]] for k in ("train", "val")}
    small["test"] = splits["test"]
    return small


def frames_by_split(splits):
    return pd.DataFrame([{"split": k, "frame": p[0].stem, "number": frame_number(p[1]), "game": game_of_frame(p[1]),
                          "viewpoint": "multi-view" if game_of_frame(p[1]) >= C.FIRST_MULTI_VIEW_GAME else "own view"}
                         for k, v in splits.items() for p in v])


def pick_showcase_frames(pairs, resolution):
    """The frames with the most car regions, the smallest visible ball and the largest car."""
    stats = []
    for pair, (_, y) in zip(pairs, SegmentationDataset(pairs, resolution)):
        y = y.numpy()
        ball_px = (y == C.BALL_CLASS).sum()
        stats.append((pair, ndi.label(y == C.CAR_CLASS)[1], ball_px if ball_px else np.inf, (y == C.CAR_CLASS).sum()))
    picks = [max(stats, key=lambda s: s[1]), min(stats, key=lambda s: s[2]), max(stats, key=lambda s: s[3])]
    return list(dict.fromkeys(p[0] for p in picks))


def grey_thumbnails(pairs, size=(18, 32)):
    thumbs = []
    for rgb_path, _ in pairs:
        img = Image.open(rgb_path).convert("L")
        img.draft("L", (size[1] * 8, size[0] * 8))
        thumbs.append(np.asarray(img.resize((size[1], size[0]), Image.BILINEAR), dtype=np.float32).ravel() / 255)
    return np.stack(thumbs)


def distance_to_nearest_train_frame(splits, size=(18, 32)):
    thumbs = {k: grey_thumbnails(v, size) for k, v in splits.items()}
    rows = []
    for split, t in thumbs.items():
        dist = np.abs(t[:, None, :] - thumbs["train"][None, :, :]).mean(-1)
        if split == "train":
            np.fill_diagonal(dist, np.inf)
        for i, j in enumerate(dist.argmin(1)):
            rows.append({"split": split, "frame": splits[split][i][0].stem,
                         "closest_train": splits["train"][j][0].stem, "distance": dist[i, j]})
    return pd.DataFrame(rows)


def downscaling_iou_ceiling(pairs, resolutions):
    """IoU of every label after downscaling to each resolution and scaling back to native size,
    plus the ball size per frame at each resolution."""
    confusion = {name: np.zeros((C.NUM_CLASSES, C.NUM_CLASSES), dtype=np.int64) for name in resolutions}
    rows = []
    for _, label_path in pairs:
        native = Image.open(label_path).convert("L")
        truth = np.asarray(native).ravel().astype(np.int64)
        for name, (h, w) in resolutions.items():
            small = native.resize((w, h), Image.NEAREST)
            pred = np.asarray(small.resize(native.size, Image.NEAREST)).ravel().astype(np.int64)
            confusion[name] += np.bincount(C.NUM_CLASSES * truth + pred,
                                           minlength=C.NUM_CLASSES ** 2).reshape(C.NUM_CLASSES, C.NUM_CLASSES)
            rows.append({"resolution": name, "frame": label_path.stem,
                         "ball_px": int((np.asarray(small) == C.BALL_CLASS).sum()),
                         "ball_in_native": bool((truth == C.BALL_CLASS).any())})
    native_px = native.size[0] * native.size[1]
    ball_sizes = pd.DataFrame(rows)
    ball_sizes = ball_sizes[ball_sizes["ball_in_native"]]
    table = []
    for name, (h, w) in resolutions.items():
        cm = confusion[name]
        inter = np.diag(cm)
        iou = inter / (cm.sum(0) + cm.sum(1) - inter)
        px = ball_sizes.loc[ball_sizes["resolution"] == name, "ball_px"]
        table.append({"resolution": name, "pixels (% of native)": 100 * h * w / native_px,
                      "car IoU ceiling": iou[C.CAR_CLASS], "ball IoU ceiling": iou[C.BALL_CLASS],
                      "median ball px": float(px.median()),
                      "ball < 16 px across (%)": 100 * float((px < SMALL_BALL_AREA).mean()),
                      "ball vanishes (%)": 100 * float((px == 0).mean())})
    return pd.DataFrame(table).set_index("resolution"), ball_sizes


def label_statistics(pairs):
    rows = []
    for rgb_path, label_path in pairs:
        y = np.asarray(Image.open(label_path).convert("L"))
        car, ball = y == C.CAR_CLASS, y == C.BALL_CLASS
        regions, n_regions = ndi.label(car)
        sizes = np.bincount(regions.ravel())[1:]
        border = np.unique(np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]]))
        rows.append({"frame": rgb_path.stem, "car_pct": 100 * car.mean(), "ball_pct": 100 * ball.mean(),
                     "car_regions": n_regions, "ball_visible": bool(ball.any()),
                     "smallest_car_px": int(sizes.min()) if n_regions else 0,
                     "cars_at_border": int((border > 0).sum())})
    return pd.DataFrame(rows)


def repaint_cars(x, car_region, colour, brightness):
    """New car paint: the shading of the car (its grey value) times a new colour, scaled so the car's mean
    grey value becomes `brightness`. Works for black, grey and white cars as well, unlike a hue shift."""
    if not car_region.any():
        return x
    grey = (0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]).unsqueeze(0)
    shading = grey * (brightness / grey[car_region.unsqueeze(0)].mean().clamp(min=1e-3))
    painted = (shading * colour.view(3, 1, 1)).clamp(0, 1)
    return torch.where(car_region.unsqueeze(0), painted, x)


def paint_colour(hue, saturation):
    """RGB colour of the given hue and saturation, scaled to a grey value of 1; saturation 0 gives grey."""
    rgb = torch.tensor([abs(hue * 6 - 3) - 1, 2 - abs(hue * 6 - 2), 2 - abs(hue * 6 - 4)]).clamp(0, 1)
    colour = 1 - saturation * (1 - rgb)
    return colour / (0.299 * colour[0] + 0.587 * colour[1] + 0.114 * colour[2])


def random_paint_colour():
    return paint_colour(float(torch.rand(1)), float(torch.rand(1)))


def large_objects(label, classes):
    """Ids of the connected object regions of `classes` covering at least MIN_DONOR_SHARE of the frame and not
    touching the frame border (so no object is cut off), the region map and the area of every region."""
    regions, n = ndi.label(np.isin(label, classes))
    areas = np.bincount(regions.ravel(), minlength=n + 1)[1:]
    large = np.flatnonzero(areas >= MIN_DONOR_SHARE * label.size) + 1
    at_border = np.unique(np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]]))
    return large[~np.isin(large, at_border)], regions, areas


def object_patch(rgb, label, regions, k, scale, angle, mirror, frame_shape):
    """Image, labels and mask of object region k, scaled, mirrored and rotated, at most 90% of the frame size."""
    sy, sx = ndi.find_objects(regions)[k - 1]
    mask = Image.fromarray(((regions[sy, sx] == k) & (label[sy, sx] > 0)).astype(np.uint8) * 255)
    parts = [Image.fromarray(rgb[sy, sx]), Image.fromarray(label[sy, sx]), mask]
    if mirror:
        parts = [p.transpose(Image.FLIP_LEFT_RIGHT) for p in parts]
    if angle:
        parts = [p.rotate(angle, resample=Image.BILINEAR if i != 1 else Image.NEAREST, expand=True)
                 for i, p in enumerate(parts)]
    h, w = parts[0].height, parts[0].width
    scale = min(scale, 0.9 * frame_shape[0] / h, 0.9 * frame_shape[1] / w)
    size = (max(2, int(w * scale)), max(2, int(h * scale)))
    patch_rgb = np.asarray(parts[0].resize(size, Image.LANCZOS))
    patch_label = np.asarray(parts[1].resize(size, Image.NEAREST))
    patch_mask = (np.asarray(parts[2].resize(size, Image.BILINEAR)) > 127) & (patch_label > 0)
    return patch_rgb, patch_label, patch_mask


def free_position(label, patch_mask, random_int, attempts=PLACEMENT_ATTEMPTS):
    """Top-left corner for the patch among `attempts` random positions: the first that covers no labelled
    object, otherwise the one that covers the smallest share of them."""
    h, w = patch_mask.shape
    best = None
    for _ in range(attempts):
        top, left = random_int(label.shape[0] - h + 1), random_int(label.shape[1] - w + 1)
        covered = (label[top:top + h, left:left + w][patch_mask] > 0).mean()
        if best is None or covered < best[0]:
            best = (covered, top, left)
        if covered == 0:
            break
    return best[1], best[2]


def paste_patch(rgb, label, patch, top, left):
    patch_rgb, patch_label, patch_mask = patch
    h, w = patch_mask.shape
    rgb[top:top + h, left:left + w][patch_mask] = patch_rgb[patch_mask]
    label[top:top + h, left:left + w][patch_mask] = patch_label[patch_mask]


def largest_complete_car_share(pairs, resolution):
    """Per frame: share of the frame covered by its largest car region that is large enough for the rotated
    copy and not cut off by the border; 0 if there is none."""
    shares = []
    for _, label_path in pairs:
        label = load_label(label_path, tuple(resolution))
        large, _, areas = large_objects(label, (C.CAR_CLASS,))
        shares.append(areas[large - 1].max() / label.size if len(large) else 0.0)
    return np.array(shares)


class SegmentationDataset(Dataset):
    """Frames and labels at `resolution`. Options: augmentation (training only, see AUGMENTATION_PARTS), one of
    the TEST_PAINTS for all cars, a rotated copy of the largest car, car-vs-background labels, all-zero inputs,
    and labels at another resolution."""

    def __init__(self, pairs, resolution=(360, 640), train=False, augmentation="none", car_paint=None, car_rotation=None,
                 car_only=False, zero_input=False, label_resolution=None, use_cache=True):
        self.pairs = pairs
        self.size = tuple(resolution)
        self.train = train
        self.parts = parse_augmentation(augmentation) if train else set()
        self.paste_probability = PASTE_PROBABILITY
        self.pose_probability = POSE_PROBABILITY
        self.car_rotation = car_rotation
        self.car_paint = car_paint
        self.car_only = car_only
        self.zero_input = zero_input
        self.label_resolution = tuple(label_resolution) if label_resolution else None
        self.use_cache = use_cache

    def __len__(self):
        return len(self.pairs)

    @staticmethod
    def _uniform(low, high):
        return float(torch.empty(1).uniform_(low, high))

    def _large_objects_of_random_frame(self, classes=(C.BALL_CLASS, C.CAR_CLASS)):
        """Image, labels, object regions and areas of a random training frame, with its complete regions of
        `classes` that cover at least MIN_DONOR_SHARE of the frame."""
        for _ in range(DONOR_ATTEMPTS):
            donor = self.pairs[int(torch.randint(len(self.pairs), (1,)))]
            donor_rgb, donor_label = load_resized_pair(*donor, self.size, self.use_cache)
            donor_rgb, donor_label = np.asarray(donor_rgb), np.asarray(donor_label)
            large, regions, areas = large_objects(donor_label, classes)
            if len(large):
                return donor_rgb, donor_label, regions, large, areas
        return None

    def _paste_random_objects(self, rgb, label, classes, share_or_scale, rotate):
        donor = self._large_objects_of_random_frame(classes)
        if donor is None:
            return rgb, label
        donor_rgb, donor_label, regions, large, areas = donor
        rgb, label = np.array(rgb), np.array(label)
        for k in large[torch.randperm(len(large))[:MAX_PASTED_OBJECTS].numpy()]:
            if rotate:
                scale, angle = self._uniform(*share_or_scale), self._uniform(-180, 180)
                mirror = torch.rand(1).item() < 0.5
            else:
                scale = np.sqrt(self._uniform(*share_or_scale) * label.size / areas[k - 1])
                angle, mirror = 0.0, False
            patch = object_patch(donor_rgb, donor_label, regions, k, scale, angle, mirror, label.shape)
            top, left = free_position(label, patch[2], lambda n: int(torch.randint(n, (1,))))
            paste_patch(rgb, label, patch, top, left)
        return Image.fromarray(rgb), Image.fromarray(label)

    def _paste_distant_objects(self, rgb, label):
        """Up to MAX_PASTED_OBJECTS large cars or balls of another training frame, shrunk to the size of far
        objects (FAR_OBJECT_SHARE of the frame), pasted at random free positions."""
        return self._paste_random_objects(rgb, label, (C.BALL_CLASS, C.CAR_CLASS), FAR_OBJECT_SHARE, rotate=False)

    def _paste_turned_cars(self, rgb, label):
        """Up to MAX_PASTED_OBJECTS large cars of another training frame, rotated by a random angle, mirrored
        in half of the cases and scaled by POSE_SCALE, pasted at random free positions (aerials, flips, walls)."""
        return self._paste_random_objects(rgb, label, (C.CAR_CLASS,), POSE_SCALE, rotate=True)

    def _rotated_copy_of_largest_car(self, rgb, label, idx):
        """Evaluation: the largest car of the frame that is not cut off by the border, rotated by `car_rotation`
        degrees, pasted where it covers no other object (position fixed per frame)."""
        large, regions, areas = large_objects(np.asarray(label), (C.CAR_CLASS,))
        if not len(large):
            return rgb, label
        rgb, label = np.array(rgb), np.array(label)
        k = large[np.argmax(areas[large - 1])]
        patch = object_patch(rgb, label, regions, k, 1.0, self.car_rotation, False, label.shape)
        rng = np.random.default_rng(idx)
        top, left = free_position(label, patch[2], lambda n: int(rng.integers(n)))
        paste_patch(rgb, label, patch, top, left)
        return Image.fromarray(rgb), Image.fromarray(label)

    def _car_paint(self, x, y):
        if torch.rand(1).item() < KEEP_ORIGINAL_PAINT:
            return x
        return repaint_cars(x, y == C.CAR_CLASS, random_paint_colour(), self._uniform(*PAINT_BRIGHTNESS))

    def augment(self, rgb, label):
        if "car_pose" in self.parts and torch.rand(1).item() < self.pose_probability:
            rgb, label = self._paste_turned_cars(rgb, label)
        if "copy_paste" in self.parts and torch.rand(1).item() < self.paste_probability:
            rgb, label = self._paste_distant_objects(rgb, label)
        return rgb, label

    def __getitem__(self, idx):
        rgb_path, label_path = self.pairs[idx]
        rgb, label = load_resized_pair(rgb_path, label_path, self.size, self.use_cache)
        if self.train:
            rgb, label = self.augment(rgb, label)
        elif self.car_rotation is not None:
            rgb, label = self._rotated_copy_of_largest_car(rgb, label, idx)
        x = TF.to_tensor(rgb)
        y = torch.from_numpy(np.array(label, dtype=np.int64))
        if "car_color" in self.parts:
            x = self._car_paint(x, y)
        elif self.car_paint:
            hue, saturation, brightness = TEST_PAINTS[self.car_paint]
            x = repaint_cars(x, y == C.CAR_CLASS, paint_colour(hue, saturation), brightness)
        x = TF.normalize(x, C.IMAGENET_MEAN, C.IMAGENET_STD)
        if self.zero_input:
            x = torch.zeros_like(x)
        if self.label_resolution and not self.train and self.label_resolution != self.size:
            y = torch.from_numpy(load_label(label_path, self.label_resolution, self.use_cache).astype(np.int64))
        if self.car_only:
            y = (y == C.CAR_CLASS).long()
        return x, y


def _make_loader(dataset, cfg, shuffle):
    options = dict(pin_memory=cfg.pin_memory and C.DEVICE.type == "cuda")
    if cfg.num_workers > 0:
        options.update(persistent_workers=True, prefetch_factor=2)
    if shuffle:
        options["generator"] = torch.Generator().manual_seed(cfg.seed)
        options["drop_last"] = len(dataset) > cfg.batch_size
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.num_workers, **options)


def make_train_val_test_loaders(cfg, splits):
    car_only = cfg.num_classes == 2
    train = SegmentationDataset(splits["train"], cfg.resolution, train=True, augmentation=cfg.augmentation,
                                car_only=car_only)
    val = SegmentationDataset(splits["val"], cfg.resolution, car_only=car_only)
    test = SegmentationDataset(splits["test"], cfg.resolution, car_only=car_only)
    return _make_loader(train, cfg, True), _make_loader(val, cfg, False), _make_loader(test, cfg, False)


def make_eval_loader(pairs, cfg, car_paint=None, car_rotation=None, label_resolution=None):
    dataset = SegmentationDataset(pairs, cfg.resolution, car_paint=car_paint, car_rotation=car_rotation,
                                  car_only=cfg.num_classes == 2, label_resolution=label_resolution)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
