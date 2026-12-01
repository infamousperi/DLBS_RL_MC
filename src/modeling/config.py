from dataclasses import dataclass
from pathlib import Path

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_CLASSES = 3
BACKGROUND_CLASS, BALL_CLASS, CAR_CLASS = 0, 1, 2
CLASS_NAMES = {BACKGROUND_CLASS: "Background", BALL_CLASS: "Ball", CAR_CLASS: "Car"}
CLASS_COLORS = ["#3b3b3b", "#39b54a", "#e8413c"]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Data"
RGB_DIR = DATA_ROOT / "Screenshots" / "RGB"
MASK_RENDER_DIR = DATA_ROOT / "Screenshots" / "Mask"
LABEL_DIR = DATA_ROOT / "TrainingLabels"
COLORED_LABEL_DIR = DATA_ROOT / "Screenshots" / "Labels"
VIDEO_DIR = DATA_ROOT / "Video"
CACHE_DIR = DATA_ROOT / "cache"
ARTIFACTS = PROJECT_ROOT / "artifacts"
MODEL_DIR = ARTIFACTS / "models"
FIGURE_DIR = ARTIFACTS / "figures"
SEED_RUNS_DIR = ARTIFACTS / "runs"

GAMES = {1: (1, 16), 2: (17, 47), 3: (48, 51), 4: (52, 70), 5: (71, 111),
         6: (112, 211), 7: (212, 310), 8: (311, 356), 9: (357, 447)}
FIRST_MULTI_VIEW_GAME = 6
SPLIT_GAMES = {"train": (1, 2, 5, 6, 7), "val": (3, 9), "test": (4, 8)}

NATIVE_RESOLUTION = (1440, 2560)
RESOLUTIONS = {"180p": (180, 320), "270p": (270, 480), "360p": (360, 640), "540p": (540, 960),
               "720p": (720, 1280), "1080p": (1080, 1920)}
MAX_TRAIN_RESOLUTION = (720, 1280)
# Above this share, Windows silently moves GPU memory into system RAM and training slows down.
GPU_MEMORY_SHARE = 0.6
MAX_GPU_MEMORY_SHARE = 0.95


@dataclass
class TrainConfig:
    resolution: tuple = (360, 640)
    batch_size: int = 4
    grad_accum_steps: int = 1
    num_workers: int = 4
    pin_memory: bool = True

    arch: str = "fcn_resnet50"
    pretrained: bool = True
    num_classes: int = NUM_CLASSES
    dropout: float = 0.1
    aux_loss: bool = True
    aux_weight: float = 0.4

    loss: str = "combo"
    dice_weight: float = 1.0
    focal_gamma: float = 2.0
    small_object_weight: float = 0.0

    lr: float = 1e-3
    lr_schedule: str = "cosine"
    weight_decay: float = 1e-4
    epochs: int = 30
    patience: int = 8
    selection_metric: str = "object_iou"
    amp: bool = True

    augmentation: str = "car_color"
    seed: int = 42
