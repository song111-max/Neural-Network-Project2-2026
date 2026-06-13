"""Visualize first-layer conv filters and summarize Part 1 results."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

PART1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART1_DIR))

from model import build_model

PJ2_ROOT = PART1_DIR.parents[1]
RESULTS_DIR = PJ2_ROOT / "results" / "part1_cifar"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"


def visualize_first_layer(checkpoint_path, out_path, max_filters=64):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = build_model(
        {
            "widths": [64, 128, 256],
            "activation": "relu",
            "use_bn": True,
            "use_dropout": True,
            "num_blocks": 1,
        }
    )
    model.load_state_dict(ckpt)
    weight = model.features[0].weight.detach().numpy()
    n = min(weight.shape[0], max_filters)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.2))
    axes = np.array(axes).reshape(-1)
    for i in range(rows * cols):
        axes[i].axis("off")
        if i >= n:
            continue
        filt = weight[i].transpose(1, 2, 0)
        filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-8)
        axes[i].imshow(filt)
    fig.suptitle("First-layer conv filters (E6_best)")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_params_table(out_path):
    summary_path = RESULTS_DIR / "all_experiments_summary.json"
    if not summary_path.exists():
        return
    with open(summary_path, encoding="utf-8") as f:
        rows = json.load(f)
    lines = ["| Experiment | Params | Best Test Acc | Train Time (s) |", "|---|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['params']:,} | {r['best_test_acc']:.4f} | {r['train_seconds']:.1f} |"
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def load_summary_rows():
    summary_path = RESULTS_DIR / "all_experiments_summary.json"
    if not summary_path.exists():
        return []
    with open(summary_path, encoding="utf-8") as f:
        return json.load(f)


def plot_ablation_bar(out_path):
    rows = load_summary_rows()
    if not rows:
        return
    labels = [r["name"].replace("_", "\n") for r in rows]
    accs = [r["best_test_acc"] * 100 for r in rows]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(labels, accs, color="C0", edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Best Test Acc (%)")
    ax.set_title("Part 1: test accuracy (30 epochs)")
    ax.set_ylim(0, 100)
    for bar, acc in zip(bars, accs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{acc:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_error_vs_params(out_path):
    rows = load_summary_rows()
    if not rows:
        return
    params = [r["params"] / 1e6 for r in rows]
    errors = [(1 - r["best_test_acc"]) * 100 for r in rows]
    names = [r["name"] for r in rows]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(params, errors, s=80, c="C0", edgecolors="black", zorder=3)
    for x, y, name in zip(params, errors, names):
        ax.annotate(
            name.replace("_", " "),
            (x, y),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_xlabel("Parameters (millions)")
    ax.set_ylabel("Test Error (%)")
    ax.set_title("Test Error vs Model Size (Part 1 Ablation)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cifarnet_architecture(out_path):
    """Draw a simple CIFARNet block diagram."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(7, 9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")

    boxes = [
        (1.5, 11.5, 7, 0.8, "Input 32x32x3"),
        (1.5, 10.2, 7, 0.8, "Conv-BN-ReLU-Pool x3 (64/128/256)"),
        (1.5, 8.9, 7, 0.8, "BasicBlock x1"),
        (1.5, 7.6, 7, 0.8, "AdaptiveAvgPool"),
        (1.5, 6.3, 7, 0.8, "Dropout + Linear -> 10"),
    ]
    for x, y, w, h, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.03",
            facecolor="0.92",
            edgecolor="black",
            linewidth=1,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)

    for y0, y1 in [(11.5, 11.0), (10.2, 9.7), (8.9, 8.4), (7.6, 7.1), (6.3, 5.8)]:
        ax.add_patch(
            FancyArrowPatch(
                (5, y0),
                (5, y1),
                arrowstyle="-|>",
                mutation_scale=10,
                linewidth=1,
                color="black",
            )
        )

    ax.text(5, 12.5, "CIFARNet (E6)", ha="center", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(CHECKPOINTS_DIR / "E6_best_best.pt"))
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        out = FIGURES_DIR / "conv_filters_E6.png"
        visualize_first_layer(ckpt, out)
        print(f"Saved {out}")
    else:
        print(f"Checkpoint not found: {ckpt}")

    write_params_table(RESULTS_DIR / "params_table.md")
    print(f"Saved {RESULTS_DIR / 'params_table.md'}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    bar_path = FIGURES_DIR / "ablation_test_acc_bar.png"
    scatter_path = FIGURES_DIR / "test_error_vs_params.png"
    arch_path = FIGURES_DIR / "cifarnet_architecture.png"
    plot_ablation_bar(bar_path)
    plot_error_vs_params(scatter_path)
    plot_cifarnet_architecture(arch_path)
    print(f"Saved {bar_path}")
    print(f"Saved {scatter_path}")
    print(f"Saved {arch_path}")


if __name__ == "__main__":
    main()
