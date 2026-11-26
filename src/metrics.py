"""Обчислення метрик класифікації, збереження JSON-результатів та побудова графіків."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .config import CLASSES, CLASS_NAMES_UA


def compute_classification_metrics(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    class_names: list[str] = CLASSES,
) -> dict[str, Any]:
    """Обчислює Accuracy, Macro-F1, Weighted-F1, per-class F1 та матрицю помилок."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    per_class_scores = f1_score(
        y_true_arr,
        y_pred_arr,
        labels=list(range(len(class_names))),
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(
        y_true_arr,
        y_pred_arr,
        labels=list(range(len(class_names))),
    )
    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true_arr, y_pred_arr, average="weighted", zero_division=0)
        ),
        "per_class_f1": {
            cls_name: float(score) for cls_name, score in zip(class_names, per_class_scores)
        },
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
    }


def save_model_result(path: Path, payload: dict[str, Any]) -> None:
    """Зберігає результати моделі у JSON з коректним UTF-8 форматуванням."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fout:
        json.dump(payload, fout, indent=2, ensure_ascii=False)


def load_model_result(path: Path) -> dict[str, Any]:
    """Зчитує збережені результати моделі з JSON-файлу."""
    with path.open("r", encoding="utf-8") as fin:
        return json.load(fin)


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: list[str],
    title: str,
    save_path: Path | None = None,
) -> plt.Figure:
    """Малює матрицю помилок із кількістю зразків та відсотком по рядку."""
    cm_arr = np.asarray(cm, dtype=float)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0)

    annot = np.empty_like(cm_arr, dtype=object)
    for r in range(cm_arr.shape[0]):
        for c in range(cm_arr.shape[1]):
            annot[r, c] = f"{int(cm_arr[r, c])}\n({cm_norm[r, c] * 100:.0f}%)"

    display_labels = [f"{c}\n({CLASS_NAMES_UA.get(c, c)})" for c in class_names]
    fig, ax = plt.subplots(figsize=(9.2, 6.6))
    sns.heatmap(
        cm_norm * 100.0,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=100.0,
        xticklabels=display_labels,
        yticklabels=display_labels,
        cbar_kws={"label": "Частка по істинному класу (%)"},
        ax=ax,
    )
    ax.set_xlabel("Прогноз моделі", fontsize=11)
    ax.set_ylabel("Істинний клас", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=0)
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_learning_curves(
    history: dict[str, list[float]],
    title: str,
    save_path: Path | None = None,
    stage_split_epoch: int | None = None,
) -> plt.Figure:
    """Будує криві Loss та Accuracy/Macro-F1 на train і val."""
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # Лівий графік: Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3.5)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="s", markersize=3.5)
    axes[0].set_title("Функція втрат (Loss)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Епоха")
    axes[0].set_ylabel("Cross-Entropy Loss")

    # Правий графік: Accuracy та Macro-F1
    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", marker="o", markersize=3.5)
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", marker="s", markersize=3.5)
    axes[1].plot(
        epochs,
        history["val_macro_f1"],
        label="Val Macro-F1",
        linestyle="--",
        marker="^",
        markersize=4,
    )
    axes[1].set_title("Точність та Macro-F1", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Епоха")
    axes[1].set_ylabel("Метрика")
    axes[1].set_ylim(0.0, 1.02)

    if stage_split_epoch is not None:
        for ax in axes:
            ax.axvline(
                stage_split_epoch + 0.5,
                color="crimson",
                linestyle=":",
                linewidth=1.6,
                label="Перехід до Stage 2 (Fine-Tuning)",
            )

    for ax in axes:
        ax.legend(loc="best", frameon=True)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_error_grid(
    df_subset: pd.DataFrame,
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    y_prob: np.ndarray | list[list[float]],
    title: str,
    save_path: Path | None = None,
    max_images: int = 12,
) -> plt.Figure:
    """Малює сітку зображень із підписами істинного та прогнозованого класів."""
    n_items = min(len(df_subset), max_images)
    if n_items == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.text(0.5, 0.5, "Немає зображень для відображення", ha="center", va="center")
        ax.axis("off")
        return fig

    ncols = min(4, n_items)
    nrows = int(np.ceil(n_items / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.2 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    for idx in range(len(axes_flat)):
        ax = axes_flat[idx]
        if idx >= n_items:
            ax.axis("off")
            continue

        row = df_subset.iloc[idx]
        with Image.open(row["abs_path"]) as img:
            ax.imshow(img.convert("RGB"))

        true_cls = CLASSES[int(y_true_arr[idx])]
        pred_cls = CLASSES[int(y_pred_arr[idx])]
        conf = float(y_prob_arr[idx, int(y_pred_arr[idx])]) * 100.0
        is_correct = int(y_true_arr[idx]) == int(y_pred_arr[idx])
        color = "#1b7837" if is_correct else "#c51b7d"

        ax.set_title(
            f"Істина: {true_cls} ({CLASS_NAMES_UA[true_cls]})\n"
            f"Прогноз: {pred_cls} ({conf:.1f}%)",
            fontsize=9.5,
            color=color,
            fontweight="bold",
        )
        ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
