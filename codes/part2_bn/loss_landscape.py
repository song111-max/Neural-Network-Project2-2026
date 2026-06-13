"""Multi-LR loss landscape and gradient predictiveness for VGG_A vs VGG_A_BatchNorm."""

import argparse
import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

PART2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART2_DIR))

from data.loaders import get_cifar_loader
from models.vgg import VGG_A, VGG_A_BatchNorm
from synthetic_data import make_synthetic_loaders
from train_utils import (
    FIGURES_DIR,
    RESULTS_DIR,
    build_min_max_curves,
    get_device,
    plot_combined_loss_landscape,
    save_json,
    set_random_seeds,
    train_one_run,
)

DEFAULT_LRS = [1e-3, 2e-3, 1e-4, 5e-4]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-items", type=int, default=5000)
    p.add_argument("--seed", type=int, default=2020)
    p.add_argument("--gradient-lr", type=float, default=0.001)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    return p.parse_args()


def _clone_state_dict(model):
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}


def run_multi_lr_experiment(
    model_cls,
    model_name,
    lrs,
    train_loader,
    val_loader,
    device,
    epochs,
    gradient_lr,
    n_items,
):
    all_loss_histories = []
    run_meta = []
    ref_state = None
    gradient_step_meta = None

    for lr in lrs:
        set_random_seeds(2020, device)
        model = model_cls()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        hist = train_one_run(
            model,
            optimizer,
            criterion,
            train_loader,
            val_loader,
            device,
            epochs_n=epochs,
            record_step_loss=True,
            record_grad_norm=True,
            tag=f"{model_name}_lr{lr}",
            save_checkpoint=False,
        )
        all_loss_histories.append(hist["losses_list"])
        run_meta.append({"lr": lr, "best_val_acc": hist["best_val_acc"]})

        if lr == gradient_lr:
            ref_state = _clone_state_dict(model)
            global_steps = sum(len(epoch_losses) for epoch_losses in hist["losses_list"])
            gradient_step_meta = {
                "lr": lr,
                "epochs": epochs,
                "n_items": n_items,
                "global_steps": global_steps,
                "description": f"end of {epochs}-epoch lr={lr} run",
            }

    min_curve, max_curve = build_min_max_curves(all_loss_histories)
    return min_curve, max_curve, run_meta, ref_state, gradient_step_meta


def flatten_grad_vector(model):
    parts = []
    for p in model.parameters():
        if p.grad is not None:
            parts.append(p.grad.detach().view(-1))
    return torch.cat(parts) if parts else torch.tensor([])


def apply_flat_update(model, flat_delta):
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.add_(flat_delta[offset: offset + n].view_as(p))
            offset += n


def gradient_predictiveness(model, train_loader, device, steps=np.linspace(-0.5, 0.5, 21)):
    """Line search along normalized gradient direction at a fixed mini-batch."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    x, y = next(iter(train_loader))
    x = x.to(device)
    y = y.to(device)

    for p in model.parameters():
        if p.grad is not None:
            p.grad.zero_()

    logits = model(x)
    loss0 = criterion(logits, y)
    loss0.backward()
    g = flatten_grad_vector(model)
    g_norm = g.norm()
    if g_norm.item() == 0:
        return steps.tolist(), [0.0] * len(steps)

    direction = g / g_norm
    base_state = copy.deepcopy(model.state_dict())

    delta_losses = []
    for alpha in steps:
        model.load_state_dict(base_state)
        apply_flat_update(model, alpha * direction)
        with torch.no_grad():
            logits = model(x)
            loss = criterion(logits, y)
        delta_losses.append((loss.item() - loss0.item()))

    return steps.tolist(), delta_losses


def max_gradient_difference(model, train_loader, device, distances=np.linspace(0, 1.0, 11)):
    """Max L2 difference between gradient at theta and theta + alpha * g/||g||."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    x, y = next(iter(train_loader))
    x = x.to(device)
    y = y.to(device)

    model.zero_grad()
    loss0 = criterion(model(x), y)
    loss0.backward()
    g0 = flatten_grad_vector(model).clone()
    g_norm = g0.norm()
    if g_norm.item() == 0:
        return distances.tolist(), [0.0] * len(distances)

    direction = g0 / g_norm
    base_state = copy.deepcopy(model.state_dict())
    diffs = []

    for alpha in distances:
        model.load_state_dict(base_state)
        apply_flat_update(model, alpha * direction)
        model.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        g1 = flatten_grad_vector(model)
        diffs.append((g1 - g0).norm().item())

    return distances.tolist(), diffs


def plot_line_search(steps_a, vals_a, steps_b, vals_b, out_path, title, ylabel):
    plt.figure(figsize=(8, 4))
    plt.plot(steps_a, vals_a, "o-", label="VGG_A", color="C0")
    plt.plot(steps_b, vals_b, "o-", label="VGG_A_BatchNorm", color="C1")
    plt.xlabel("Step size alpha (along g/||g||)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    if args.smoke:
        args.n_items = 500
        args.epochs = 1
        args.batch_size = 64

    device = get_device()
    print("device:", device)

    if args.synthetic or args.smoke:
        train_loader, val_loader = make_synthetic_loaders(
            n_train=500 if args.smoke else args.n_items,
            n_test=200,
            batch_size=args.batch_size,
        )
    else:
        train_loader = get_cifar_loader(
            batch_size=args.batch_size, train=True, shuffle=True, n_items=args.n_items
        )
        val_loader = get_cifar_loader(
            batch_size=args.batch_size, train=False, shuffle=False, n_items=min(args.n_items, 1000)
            if args.n_items > 0
            else -1,
        )

    print("Running multi-LR loss landscape for VGG_A ...")
    no_bn_min, no_bn_max, no_bn_meta, ref_state_a, grad_meta_a = run_multi_lr_experiment(
        VGG_A,
        "vgg_a",
        DEFAULT_LRS,
        train_loader,
        val_loader,
        device,
        args.epochs,
        args.gradient_lr,
        args.n_items,
    )
    print("Running multi-LR loss landscape for VGG_A_BatchNorm ...")
    bn_min, bn_max, bn_meta, ref_state_bn, grad_meta_bn = run_multi_lr_experiment(
        VGG_A_BatchNorm,
        "vgg_a_bn",
        DEFAULT_LRS,
        train_loader,
        val_loader,
        device,
        args.epochs,
        args.gradient_lr,
        args.n_items,
    )

    if ref_state_a is None or ref_state_bn is None:
        raise RuntimeError(
            f"gradient-lr={args.gradient_lr} not found in learning rates {DEFAULT_LRS}"
        )

    combined_path = FIGURES_DIR / "loss_landscape_combined.png"
    plot_combined_loss_landscape(no_bn_min, no_bn_max, bn_min, bn_max, combined_path)

    grad_note = (
        f"at end of {args.epochs}-epoch training "
        f"(lr={args.gradient_lr}, n={args.n_items})"
    )
    model_a = VGG_A().to(device)
    model_bn = VGG_A_BatchNorm().to(device)
    model_a.load_state_dict(ref_state_a)
    model_bn.load_state_dict(ref_state_bn)

    steps_a, dloss_a = gradient_predictiveness(model_a, train_loader, device)
    steps_b, dloss_b = gradient_predictiveness(model_bn, train_loader, device)
    gp_path = FIGURES_DIR / "gradient_predictiveness.png"
    plot_line_search(
        steps_a,
        dloss_a,
        steps_b,
        dloss_b,
        gp_path,
        f"Gradient predictiveness ({grad_note})",
        "Delta loss",
    )

    dist_a, diff_a = max_gradient_difference(model_a, train_loader, device)
    dist_b, diff_b = max_gradient_difference(model_bn, train_loader, device)
    mgd_path = FIGURES_DIR / "max_gradient_difference.png"
    plot_line_search(
        dist_a,
        diff_a,
        dist_b,
        diff_b,
        mgd_path,
        f"Maximum gradient difference ({grad_note})",
        "||g(theta+alpha d) - g(theta)||_2",
    )

    summary = {
        "learning_rates": DEFAULT_LRS,
        "epochs": args.epochs,
        "n_items": args.n_items,
        "vgg_a_runs": no_bn_meta,
        "vgg_a_bn_runs": bn_meta,
        "no_bn_band_width_mean": float(np.mean(np.array(no_bn_max) - np.array(no_bn_min))),
        "bn_band_width_mean": float(np.mean(np.array(bn_max) - np.array(bn_min))),
        "gradient_measurement": {
            "lr": args.gradient_lr,
            "epochs": args.epochs,
            "n_items": args.n_items,
            "note": "weights after lr run in loss-band experiment",
            "vgg_a": grad_meta_a,
            "vgg_a_bn": grad_meta_bn,
        },
    }
    save_json(summary, RESULTS_DIR / "loss_landscape_summary.json")
    print(f"Saved {combined_path}")
    print(f"Saved {gp_path}")
    print(f"Saved {mgd_path}")


if __name__ == "__main__":
    main()
