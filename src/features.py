"""Екстракція ручних візуальних ознак (колір, форма HOG, краї Sobel, текстура LBP) для класичного ML."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.filters import sobel

RGB_BINS = 16
HSV_H_BINS = 16
HSV_S_BINS = 8
HSV_V_BINS = 8
LBP_POINTS = 8
LBP_RADIUS = 1


def _safe_skewness(values: np.ndarray) -> float:
    """Обчислює коефіцієнт асиметрії без поділу на нуль для однорідних каналів."""
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-8:
        return 0.0
    centered = (values - mean) / std
    return float(np.mean(centered**3))


def _normalized_hist(values: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    """Нормована гістограма ймовірностей фіксованої довжини."""
    hist, _ = np.histogram(values, bins=bins, range=value_range)
    total = float(hist.sum())
    return (hist / total if total > 0 else hist).astype(np.float32)


def get_feature_names() -> list[str]:
    """Повертає впорядкований список імен усіх 420 ознак із префіксом групи."""
    names: list[str] = []
    for ch in ("R", "G", "B"):
        names.extend(f"RGB_{ch}_hist_{i}" for i in range(RGB_BINS))
    for ch in ("R", "G", "B"):
        names.extend([f"RGB_{ch}_mean", f"RGB_{ch}_std", f"RGB_{ch}_skew"])

    names.extend(f"HSV_H_hist_{i}" for i in range(HSV_H_BINS))
    names.extend(f"HSV_S_hist_{i}" for i in range(HSV_S_BINS))
    names.extend(f"HSV_V_hist_{i}" for i in range(HSV_V_BINS))
    for ch in ("H", "S", "V"):
        names.extend([f"HSV_{ch}_mean", f"HSV_{ch}_std"])

    for q_idx in range(4):
        for ch in ("R", "G", "B"):
            names.extend([f"Spatial_Q{q_idx}_{ch}_mean", f"Spatial_Q{q_idx}_{ch}_std"])

    names.extend(f"HOG_{i}" for i in range(288))
    names.extend(["Edges_sobel_mean", "Edges_sobel_std", "Edges_sobel_p90"])
    names.extend(f"LBP_bin_{i}" for i in range(LBP_POINTS + 2))
    return names


def extract_image_features(image_path: str | Path) -> np.ndarray:
    """Витягує вектор із 420 інтерпретованих ознак кольору, простору, форми та текстури."""
    with Image.open(image_path) as img:
        rgb_128 = np.asarray(
            img.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        rgb_64 = np.asarray(
            img.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

    parts: list[np.ndarray] = []

    # 1. Глобальні гістограми та статистики RGB (48 + 9 = 57 ознак)
    for ch in range(3):
        parts.append(_normalized_hist(rgb_128[:, :, ch], RGB_BINS, (0.0, 1.0)))
    rgb_stats: list[float] = []
    for ch in range(3):
        channel = rgb_128[:, :, ch]
        rgb_stats.extend([float(channel.mean()), float(channel.std()), _safe_skewness(channel)])
    parts.append(np.asarray(rgb_stats, dtype=np.float32))

    # 2. Гістограми та статистики HSV (32 + 6 = 38 ознак)
    hsv_128 = rgb2hsv(rgb_128)
    for ch, bins in ((0, HSV_H_BINS), (1, HSV_S_BINS), (2, HSV_V_BINS)):
        parts.append(_normalized_hist(hsv_128[:, :, ch], bins, (0.0, 1.0)))
    hsv_stats: list[float] = []
    for ch in range(3):
        channel = hsv_128[:, :, ch]
        hsv_stats.extend([float(channel.mean()), float(channel.std())])
    parts.append(np.asarray(hsv_stats, dtype=np.float32))

    # 3. Просторова сітка 2x2: статистика кольору в кожному квадранті (24 ознаки)
    spatial_stats: list[float] = []
    for r0, r1 in ((0, 64), (64, 128)):
        for c0, c1 in ((0, 64), (64, 128)):
            patch = rgb_128[r0:r1, c0:c1]
            for ch in range(3):
                spatial_stats.extend([float(patch[:, :, ch].mean()), float(patch[:, :, ch].std())])
    parts.append(np.asarray(spatial_stats, dtype=np.float32))

    # 4. Форма та контури (HOG 288 + градієнт Собеля 3 = 291 ознака)
    gray_64 = rgb2gray(rgb_64).astype(np.float32)
    hog_vec = hog(
        gray_64,
        orientations=8,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        feature_vector=True,
    ).astype(np.float32)
    parts.append(hog_vec)

    edges = sobel(gray_64)
    edge_stats = np.asarray(
        [float(edges.mean()), float(edges.std()), float(np.percentile(edges, 90))],
        dtype=np.float32,
    )
    parts.append(edge_stats)

    # 5. Текстура: локальні бінарні патерни LBP (10 ознак)
    gray_u8 = np.clip(gray_64 * 255.0, 0, 255).astype(np.uint8)
    lbp = local_binary_pattern(gray_u8, P=LBP_POINTS, R=LBP_RADIUS, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=np.arange(LBP_POINTS + 3))
    lbp_total = float(lbp_hist.sum())
    parts.append((lbp_hist / lbp_total if lbp_total > 0 else lbp_hist).astype(np.float32))

    return np.concatenate(parts, axis=0)


def extract_split_features(df: pd.DataFrame, desc: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Витягує матрицю ознак X та вектор міток y для вибраного спліту DataFrame."""
    label_prefix = f"[{desc}] " if desc else ""
    print(f"{label_prefix}Витяг 420 візуальних ознак для {len(df)} зображень...")
    features = [extract_image_features(path) for path in df["abs_path"]]
    X = np.vstack(features).astype(np.float32)
    y = df["class_id"].to_numpy(dtype=np.int64)
    return X, y
