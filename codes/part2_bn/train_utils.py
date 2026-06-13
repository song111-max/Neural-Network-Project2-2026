"""Shared training utilities for Part 2 VGG experiments."""

import json
import os
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "part2_bn"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"


def ensure_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_random_seeds(seed_value=2020, device="cpu"):
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    random.seed(seed_value)
    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def evaluate(model, data_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in data_loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


def train_one_run(
    model,
    optimizer,
    criterion,
    train_loader,
    val_loader,
    device,
    epochs_n=20,
    record_step_loss=True,
    record_grad_norm=False,
    tag="model",
    save_checkpoint=True,
):
    """Train model and optionally record per-step loss / gradient norms."""
    ensure_dirs()
    model.to(device)

    learning_curve = []
    val_loss_curve = []
    train_acc_curve = []
    val_acc_curve = []
    losses_list = []
    grad_norms_list = []

    best_val_acc = 0.0
    best_state = None

    for epoch in tqdm(range(epochs_n), desc=f"train:{tag}", unit="epoch"):
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        step_losses = []
        step_grad_norms = []

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)

            if record_step_loss:
                step_losses.append(loss.item())

            loss.backward()

            if record_grad_norm:
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.norm(2).item() ** 2
                step_grad_norms.append(total_norm ** 0.5)

            optimizer.step()

            epoch_loss += loss.item() * x.size(0)
            epoch_correct += (logits.argmax(dim=1) == y).sum().item()
            epoch_total += x.size(0)

        train_loss = epoch_loss / epoch_total
        train_acc = epoch_correct / epoch_total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        learning_curve.append(train_loss)
        val_loss_curve.append(val_loss)
        train_acc_curve.append(train_acc)
        val_acc_curve.append(val_acc)
        losses_list.append(step_losses)
        grad_norms_list.append(step_grad_norms)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if save_checkpoint and best_state is not None:
        ckpt_path = CHECKPOINTS_DIR / f"{tag}_best.pt"
        torch.save(
            {
                "state_dict": best_state,
                "best_val_acc": best_val_acc,
                "train_loss": learning_curve,
                "val_loss": val_loss_curve,
                "train_acc": train_acc_curve,
                "val_acc": val_acc_curve,
            },
            ckpt_path,
        )

    history = {
        "tag": tag,
        "learning_curve": learning_curve,
        "val_loss_curve": val_loss_curve,
        "train_acc_curve": train_acc_curve,
        "val_acc_curve": val_acc_curve,
        "best_val_acc": best_val_acc,
        "losses_list": losses_list,
        "grad_norms_list": grad_norms_list,
    }
    return history


def plot_training_comparison(histories, out_path):
    ensure_dirs()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for hist in histories:
        label = hist["tag"]
        axes[0].plot(hist["learning_curve"], label=f"{label} train")
        axes[0].plot(hist["val_loss_curve"], linestyle="--", label=f"{label} val")
        axes[1].plot(hist["train_acc_curve"], label=f"{label} train")
        axes[1].plot(hist["val_acc_curve"], linestyle="--", label=f"{label} val")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training / Validation Loss")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training / Validation Accuracy")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_min_max_curves(all_loss_histories):
    """all_loss_histories: list of losses_list from train_one_run (per LR run)."""
    flat_runs = []
    for run in all_loss_histories:
        flat = [v for epoch in run for v in epoch]
        flat_runs.append(flat)

    max_steps = max(len(flat) for flat in flat_runs)
    min_curve = []
    max_curve = []
    for step_idx in range(max_steps):
        values = [flat[step_idx] for flat in flat_runs if step_idx < len(flat)]
        min_curve.append(min(values))
        max_curve.append(max(values))
    return min_curve, max_curve


def plot_loss_landscape_band(min_curve, max_curve, label, out_path, color="C0", alpha=0.35):
    ensure_dirs()
    steps = np.arange(len(min_curve))
    plt.figure(figsize=(8, 4))
    plt.plot(steps, min_curve, color=color, label=f"{label} min")
    plt.plot(steps, max_curve, color=color, linestyle="--", label=f"{label} max")
    plt.fill_between(steps, min_curve, max_curve, color=color, alpha=alpha)
    plt.xlabel("Training step")
    plt.ylabel("Batch loss")
    plt.title(f"Loss landscape band ({label})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_combined_loss_landscape(no_bn_min, no_bn_max, bn_min, bn_max, out_path):
    ensure_dirs()
    steps = np.arange(len(no_bn_min))
    plt.figure(figsize=(10, 5))
    plt.plot(steps, no_bn_min, color="C0", label="VGG_A min")
    plt.plot(steps, no_bn_max, color="C0", linestyle="--", label="VGG_A max")
    plt.fill_between(steps, no_bn_min, no_bn_max, color="C0", alpha=0.25, label="VGG_A band")
    steps_bn = np.arange(len(bn_min))
    plt.plot(steps_bn, bn_min, color="C1", label="VGG_A_BN min")
    plt.plot(steps_bn, bn_max, color="C1", linestyle="--", label="VGG_A_BN max")
    plt.fill_between(steps_bn, bn_min, bn_max, color="C1", alpha=0.25, label="VGG_A_BN band")
    plt.xlabel("Training step")
    plt.ylabel("Batch loss")
    plt.title("Loss landscape: VGG_A vs VGG_A_BatchNorm (multi-LR)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_json(obj, path):
    ensure_dirs()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
