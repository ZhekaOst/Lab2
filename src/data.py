"""Завантаження датасету TrashNet, стратифікований спліт, статистика каналів та PyTorch Dataset."""

from __future__ import annotations

import hashlib
import random
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

from .config import (
    CLASSES,
    CLASS_TO_IDX,
    DATASET_URLS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    RAW_DATA_DIR,
    ROOT_DIR,
    SEED,
    SPLITS_CSV,
    ensure_project_dirs,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _find_extracted_dataset_dir(base_dir: Path) -> Path | None:
    """Шукає розпаковану директорію з 6 папками класів."""
    candidates = [base_dir / "dataset-resized", base_dir]
    for candidate in candidates:
        if candidate.is_dir() and all((candidate / cls_name).is_dir() for cls_name in CLASSES):
            return candidate
    return None


def download_and_extract_trashnet() -> Path:
    """Завантажує архів TrashNet з GitHub/HuggingFace і розпаковує його в data/raw/."""
    ensure_project_dirs()
    existing = _find_extracted_dataset_dir(RAW_DATA_DIR)
    if existing is not None:
        return existing

    zip_path = RAW_DATA_DIR / "dataset-resized.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 10_000_000:
        last_error: Exception | None = None
        for url in DATASET_URLS:
            try:
                print(f"Завантаження TrashNet із {url} ...")
                response = requests.get(url, stream=True, timeout=60)
                response.raise_for_status()
                tmp_path = zip_path.with_suffix(".zip.part")
                with tmp_path.open("wb") as fout:
                    for chunk in response.iter_content(chunk_size=65536):
                        if chunk:
                            fout.write(chunk)
                tmp_path.replace(zip_path)
                print(f"Архів збережено ({zip_path.stat().st_size / (1024 * 1024):.1f} МБ).")
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                print(f"Не вдалося завантажити з {url}: {exc}")
        else:
            raise RuntimeError(f"Не вдалося завантажити TrashNet з жодного джерела: {last_error}")

    print(f"Розпакування {zip_path.name} у {RAW_DATA_DIR.relative_to(ROOT_DIR).as_posix()} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            if "__MACOSX" in name or Path(name).name.startswith("."):
                continue
            zf.extract(member, RAW_DATA_DIR)

    dataset_dir = _find_extracted_dataset_dir(RAW_DATA_DIR)
    if dataset_dir is None:
        raise FileNotFoundError(
            f"Після розпакування не знайдено папки всіх 6 класів у {RAW_DATA_DIR}"
        )
    return dataset_dir


def _file_md5(file_path: Path) -> str:
    """Обчислює MD5-геш файлу для пошуку точних дублікатів."""
    hasher = hashlib.md5()
    with file_path.open("rb") as fin:
        for chunk in iter(lambda: fin.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_dataset_images(dataset_dir: Path) -> pd.DataFrame:
    """Сканує 6 папок класів і збирає метадані зображень."""
    records: list[dict[str, Any]] = []
    for cls_name in CLASSES:
        cls_dir = dataset_dir / cls_name
        files = sorted(
            p
            for p in cls_dir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in files:
            with Image.open(img_path) as img:
                width, height = img.size
            records.append(
                {
                    "rel_path": img_path.relative_to(ROOT_DIR).as_posix(),
                    "filename": img_path.name,
                    "label": cls_name,
                    "class_id": CLASS_TO_IDX[cls_name],
                    "width": int(width),
                    "height": int(height),
                    "md5": _file_md5(img_path),
                }
            )
    df = pd.DataFrame(records).sort_values("rel_path").reset_index(drop=True)
    return df


def prepare_splits(force: bool = False) -> pd.DataFrame:
    """Створює або зчитує фіксований стратифікований спліт 70% train / 15% val / 15% test."""
    ensure_project_dirs()
    if SPLITS_CSV.exists() and not force:
        return pd.read_csv(SPLITS_CSV, encoding="utf-8")

    dataset_dir = download_and_extract_trashnet()
    df = scan_dataset_images(dataset_dir)

    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["class_id"],
        random_state=SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["class_id"],
        random_state=SEED,
    )

    split_frames = []
    for split_name, part_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        copy_df = part_df.copy()
        copy_df["split"] = split_name
        split_frames.append(copy_df)

    full_df = pd.concat(split_frames, ignore_index=True)
    full_df = full_df.sort_values(["split", "rel_path"]).reset_index(drop=True)
    full_df.to_csv(SPLITS_CSV, index=False, encoding="utf-8")
    return full_df


def load_splits() -> dict[str, pd.DataFrame]:
    """Повертає словник train/val/test DataFrame з абсолютними шляхами до зображень."""
    download_and_extract_trashnet()
    full_df = prepare_splits(force=False)
    full_df["abs_path"] = full_df["rel_path"].map(lambda rel: str(ROOT_DIR / rel))
    return {
        split_name: full_df[full_df["split"] == split_name].reset_index(drop=True)
        for split_name in ("train", "val", "test")
    }


def compute_channel_stats(
    train_df: pd.DataFrame, image_size: int = 96
) -> tuple[list[float], list[float]]:
    """Обчислює середнє та стандартне відхилення по RGB-каналах виключно на train."""
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for img_path in train_df["abs_path"]:
        with Image.open(img_path) as img:
            resized = img.convert("RGB").resize(
                (image_size, image_size), Image.Resampling.BILINEAR
            )
            arr = np.asarray(resized, dtype=np.float64) / 255.0
        pixels = arr.reshape(-1, 3)
        channel_sum += pixels.sum(axis=0)
        channel_sq_sum += np.square(pixels).sum(axis=0)
        total_pixels += pixels.shape[0]

    mean = channel_sum / total_pixels
    variance = np.maximum(channel_sq_sum / total_pixels - np.square(mean), 1e-12)
    std = np.sqrt(variance)
    return mean.round(6).tolist(), std.round(6).tolist()


def compute_class_weights(train_df: pd.DataFrame, power: float = 0.5) -> torch.Tensor:
    """Обчислює м'які ваги класів для збалансування рідкісного класу trash."""
    counts = train_df["class_id"].value_counts().sort_index()
    ordered_counts = np.array([counts[idx] for idx in range(len(CLASSES))], dtype=np.float64)
    raw_weights = (ordered_counts.sum() / (len(CLASSES) * ordered_counts)) ** power
    normalized = raw_weights / raw_weights.mean()
    return torch.tensor(normalized, dtype=torch.float32)


class RandomRot90:
    """Точний поворот PIL-зображення на 0°, 90°, 180° або 270° без чорних кутів."""

    _TRANSFORMS = (
        None,
        Image.Transpose.ROTATE_90,
        Image.Transpose.ROTATE_180,
        Image.Transpose.ROTATE_270,
    )

    def __call__(self, img: Image.Image) -> Image.Image:
        op = random.choice(self._TRANSFORMS)
        return img if op is None else img.transpose(op)


def get_cnn_transforms(
    mean: list[float], std: list[float], img_size: int = 128
) -> dict[str, transforms.Compose]:
    """Трансформації та аугментації без чорних кутів для власної ScratchCNN."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                img_size, scale=(0.75, 1.0), ratio=(0.85, 1.15)
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            RandomRot90(),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return {"train": train_tf, "eval": eval_tf}


def get_resnet_transforms(img_size: int = 192) -> dict[str, transforms.Compose]:
    """Трансформації та аугментації для ResNet-18 з ImageNet-нормалізацією."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            RandomRot90(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return {"train": train_tf, "eval": eval_tf}


class TrashNetDataset(Dataset):
    """PyTorch Dataset із кешуванням попередньо ресайзнутих RGB-зображень у RAM."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform: transforms.Compose | None = None,
        preload_size: int | None = None,
    ) -> None:
        self.labels = df["class_id"].astype(int).tolist()
        self.paths = df["abs_path"].tolist()
        self.transform = transform
        self.images: list[Image.Image] = []

        for path in self.paths:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                if preload_size is not None:
                    rgb = rgb.resize(
                        (preload_size, preload_size), Image.Resampling.BILINEAR
                    )
                else:
                    rgb.load()
                self.images.append(rgb)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        image = self.images[idx]
        if self.transform is not None:
            tensor = self.transform(image)
        else:
            tensor = transforms.ToTensor()(image)
        return tensor, self.labels[idx]
