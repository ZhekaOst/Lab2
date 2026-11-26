"""Зведення результатів трьох моделей у таблицю metrics.csv та порівняльні графіки."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CLASSES, CLASS_NAMES_UA, FIGURES_DIR, RESULTS_DIR
from .metrics import load_model_result

MODEL_FILES = ("rf.json", "cnn.json", "resnet.json")


def load_all_model_results(results_dir: Path = RESULTS_DIR) -> dict[str, dict[str, Any]]:
    """Зчитує збережені JSON-звіти для всіх трьох моделей."""
    results: dict[str, dict[str, Any]] = {}
    for fname in MODEL_FILES:
        fpath = results_dir / fname
        if fpath.exists():
            payload = load_model_result(fpath)
            results[payload["model_name"]] = payload
    return results


def build_summary_table(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Агрегує ключові метрики моделей у DataFrame та зберігає results/metrics.csv."""
    results = load_all_model_results(results_dir)
    rows = []
    for model_name, data in results.items():
        row: dict[str, Any] = {
            "model_name": model_name,
            "complexity_level": data["complexity_level"],
            "test_accuracy": round(float(data["test_accuracy"]), 4),
            "test_macro_f1": round(float(data["test_macro_f1"]), 4),
            "test_weighted_f1": round(float(data["test_weighted_f1"]), 4),
            "val_accuracy": round(float(data["val_accuracy"]), 4),
            "val_macro_f1": round(float(data["val_macro_f1"]), 4),
            "train_time_sec": round(float(data["train_time_sec"]), 2),
            "inference_ms_per_image": round(float(data["inference_ms_per_image"]), 3),
            "model_size_mb": round(float(data["model_size_mb"]), 2),
            "num_parameters": int(data["num_parameters"]),
        }
        for cls_name in CLASSES:
            row[f"f1_{cls_name}"] = round(float(data["per_class_f1"][cls_name]), 4)
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    csv_path = results_dir / "metrics.csv"
    summary_df.to_csv(csv_path, index=False, encoding="utf-8")
    return summary_df


def plot_model_comparison(
    summary_df: pd.DataFrame,
    results_dict: dict[str, dict[str, Any]],
    save_dir: Path = FIGURES_DIR,
) -> tuple[plt.Figure, plt.Figure]:
    """Будує підсумкові графіки порівняння моделей та per-class F1."""
    save_dir.mkdir(parents=True, exist_ok=True)
    models = summary_df["model_name"].tolist()
    short_labels = [m.replace(" (", "\n(") for m in models]

    # Графік 1: Загальна якість (Accuracy, Macro-F1) + компроміс Accuracy vs Час інференсу
    fig1, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    x = np.arange(len(models))
    width = 0.34

    acc_vals = summary_df["test_accuracy"].to_numpy() * 100.0
    f1_vals = summary_df["test_macro_f1"].to_numpy() * 100.0

    bars1 = axes[0].bar(x - width / 2, acc_vals, width, label="Test Accuracy (%)", color="#2b8cbe")
    bars2 = axes[0].bar(x + width / 2, f1_vals, width, label="Test Macro-F1 (%)", color="#e6550d")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_labels, fontsize=9.5)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Значення метрики (%)")
    axes[0].set_title("Порівняння якості трьох моделей на Test", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="lower right", frameon=True)

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            axes[0].annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    inf_ms = summary_df["inference_ms_per_image"].to_numpy()
    sizes = np.clip(summary_df["model_size_mb"].to_numpy(), 1.5, 60.0) * 18.0
    colors = ["#66c2a5", "#fc8d62", "#8da0cb"]

    for idx, model_name in enumerate(models):
        axes[1].scatter(
            inf_ms[idx],
            f1_vals[idx],
            s=sizes[idx],
            color=colors[idx % len(colors)],
            edgecolors="black",
            linewidth=1.1,
            alpha=0.88,
            label=f"{model_name} ({summary_df['model_size_mb'].iloc[idx]:.1f} МБ)",
        )
        axes[1].annotate(
            f"{model_name.split(' (')[0]}\n({f1_vals[idx]:.1f}%, {inf_ms[idx]:.1f} мс)",
            xy=(inf_ms[idx], f1_vals[idx]),
            xytext=(8, -6 if idx == 2 else 8),
            textcoords="offset points",
            fontsize=9,
        )

    axes[1].set_xlabel("Середній час інференсу на CPU (мс / зображення)")
    axes[1].set_ylabel("Test Macro-F1 (%)")
    axes[1].set_title(
        "Компроміс «Якість vs Швидкість інференсу»\n(площа маркера пропорційна розміру моделі)",
        fontsize=11.5,
        fontweight="bold",
    )
    axes[1].set_ylim(max(30.0, float(f1_vals.min()) - 10.0), 103.0)
    axes[1].set_xlim(0.0, float(inf_ms.max()) * 1.48 + 1.0)
    axes[1].legend(
        loc="lower right",
        fontsize=8.5,
        frameon=True,
        markerscale=0.45,
        labelspacing=0.6,
    )

    fig1.suptitle(
        "TrashNet: зростання складності моделі підвищує якість класифікації",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig1.savefig(save_dir / "model_comparison.png", dpi=150, bbox_inches="tight")

    # Графік 2: F1-score по кожному класу
    fig2, ax2 = plt.subplots(figsize=(11.5, 5.2))
    cls_x = np.arange(len(CLASSES))
    bar_w = 0.25
    palette = ["#66c2a5", "#fc8d62", "#8da0cb"]

    for m_idx, model_name in enumerate(models):
        per_cls = results_dict[model_name]["per_class_f1"]
        vals = [per_cls[c] * 100.0 for c in CLASSES]
        offset = (m_idx - 1) * bar_w
        bars = ax2.bar(
            cls_x + offset,
            vals,
            bar_w,
            label=model_name,
            color=palette[m_idx % len(palette)],
        )
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2.set_xticks(cls_x)
    ax2.set_xticklabels([f"{c}\n({CLASS_NAMES_UA[c]})" for c in CLASSES], fontsize=10)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("F1-score (%)")
    ax2.set_title(
        "F1-score по кожному з 6 класів TrashNet для трьох моделей",
        fontsize=13,
        fontweight="bold",
        pad=28,
    )
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=3,
        frameon=True,
        fontsize=9.2,
    )
    plt.tight_layout()
    fig2.savefig(save_dir / "per_class_f1.png", dpi=150, bbox_inches="tight")

    return fig1, fig2
