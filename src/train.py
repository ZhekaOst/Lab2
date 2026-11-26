"""Уніфіковані цикли навчання, валідації та вимірювання інференсу для PyTorch-моделей."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def evaluate_torch_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Оцінює PyTorch-модель на вибраному DataLoader без обчислення градієнтів."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        probs = torch.softmax(logits, dim=1)
        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_prob, axis=1)

    return {
        "loss": total_loss / max(total_samples, 1),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: Any | None = None,
    step_scheduler_per_batch: bool = False,
) -> tuple[float, float]:
    """Виконує одну епоху навчання і повертає (train_loss, train_accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total_samples = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        if scheduler is not None and step_scheduler_per_batch:
            scheduler.step()

        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_samples += batch_size

    return total_loss / max(total_samples, 1), correct / max(total_samples, 1)


def train_torch_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any | None,
    epochs: int,
    device: torch.device,
    checkpoint_path: Path,
    early_stop_patience: int = 12,
    start_epoch: int = 1,
    history: dict[str, list[float]] | None = None,
    step_scheduler_per_batch: bool = False,
) -> tuple[nn.Module, dict[str, list[float]], dict[str, Any]]:
    """Навчає PyTorch-модель, зберігаючи чекпоїнт із найкращим val Macro-F1."""
    if history is None:
        history = {
            "epoch": [],
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "val_macro_f1": [],
            "lr": [],
            "epoch_sec": [],
        }

    best_score: tuple[float, float] = (-1.0, -1.0)
    if history["val_macro_f1"]:
        best_idx = int(np.argmax(history["val_macro_f1"]))
        best_score = (
            float(history["val_macro_f1"][best_idx]),
            float(history["val_acc"][best_idx]),
        )

    best_epoch = int(history["epoch"][int(np.argmax(history["val_macro_f1"]))]) if history["val_macro_f1"] else 0
    epochs_without_improve = 0
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for offset in range(epochs):
        epoch = start_epoch + offset
        t0 = time.perf_counter()

        train_loss, train_acc = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scheduler=scheduler,
            step_scheduler_per_batch=step_scheduler_per_batch,
        )
        val_metrics = evaluate_torch_model(model, val_loader, criterion, device)
        if scheduler is not None and not step_scheduler_per_batch:
            scheduler.step()

        elapsed = time.perf_counter() - t0
        current_lr = float(optimizer.param_groups[-1]["lr"])

        history["epoch"].append(int(epoch))
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_metrics["loss"]))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_metrics["accuracy"]))
        history["val_macro_f1"].append(float(val_metrics["macro_f1"]))
        history["lr"].append(current_lr)
        history["epoch_sec"].append(float(elapsed))

        score = (float(val_metrics["macro_f1"]), float(val_metrics["accuracy"]))
        improved = ""
        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
            improved = " *"
        else:
            epochs_without_improve += 1

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} val_loss={val_metrics['loss']:.4f} | "
            f"train_acc={train_acc:.3f} val_acc={val_metrics['accuracy']:.3f} | "
            f"val_f1={val_metrics['macro_f1']:.3f} | lr={current_lr:.2e} | {elapsed:.1f}s{improved}"
        )

        if epochs_without_improve >= early_stop_patience:
            print(f"Early stopping на епосі {epoch} (найкраща епоха: {best_epoch}).")
            break

    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    best_val_metrics = evaluate_torch_model(model, val_loader, criterion, device)
    best_val_metrics["best_epoch"] = best_epoch
    return model, history, best_val_metrics


@torch.no_grad()
def measure_torch_inference_ms(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Вимірює середній час інференсу на одне зображення (мс) на заданому DataLoader."""
    model.eval()
    # Короткий прогрів одного батча для стабільних таймінгів
    for inputs, _ in loader:
        _ = model(inputs.to(device))
        break

    total_samples = 0
    t0 = time.perf_counter()
    for inputs, _ in loader:
        inputs = inputs.to(device)
        _ = model(inputs)
        total_samples += inputs.size(0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / max(total_samples, 1)
