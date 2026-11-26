"""Глобальна конфігурація, шляхи, класи TrashNet та налаштування відтворюваності."""

from __future__ import annotations

import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
SPLITS_CSV = DATA_DIR / "splits.csv"
MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

SEED = 42

CLASSES: list[str] = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
CLASS_TO_IDX: dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS: dict[int, str] = {idx: cls_name for idx, cls_name in enumerate(CLASSES)}

CLASS_NAMES_UA: dict[str, str] = {
    "cardboard": "Картон",
    "glass": "Скло",
    "metal": "Метал",
    "paper": "Папір",
    "plastic": "Пластик",
    "trash": "Інше сміття",
}

DATASET_URLS: list[str] = [
    "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip",
    "https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip",
]

IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]


def ensure_project_dirs() -> None:
    """Створює необхідні директорії проєкту, якщо їх ще немає."""
    for directory in (DATA_DIR, RAW_DATA_DIR, MODELS_DIR, RESULTS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Фіксує генератори випадкових чисел і кількість CPU-потоків PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cpu_threads = min(8, os.cpu_count() or 4)
    torch.set_num_threads(cpu_threads)


def configure_plots() -> None:
    """Налаштовує єдиний охайний стиль графіків із підтримкою кирилиці."""
    sns.set_theme(
        style="whitegrid",
        palette="Set2",
        rc={
            "font.family": "DejaVu Sans",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        },
    )
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
