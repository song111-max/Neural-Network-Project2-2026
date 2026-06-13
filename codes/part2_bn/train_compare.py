"""Compare VGG_A with and without BatchNorm on CIFAR-10."""

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

PART2_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART2_DIR))

from data.loaders import get_cifar_loader
from models.vgg import VGG_A, VGG_A_BatchNorm, get_number_of_parameters
from synthetic_data import make_synthetic_loaders
from train_utils import (
    FIGURES_DIR,
    RESULTS_DIR,
    evaluate,
    get_device,
    plot_training_comparison,
    save_json,
    set_random_seeds,
    train_one_run,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-items", type=int, default=-1, help="Use subset for quick debug")
    p.add_argument("--seed", type=int, default=2020)
    p.add_argument("--smoke", action="store_true", help="Quick smoke test (500 samples, 2 epochs)")
    p.add_argument("--synthetic", action="store_true", help="Use random synthetic data (no download)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        args.n_items = 500
        args.epochs = 2
        args.batch_size = 64

    device = get_device()
    set_random_seeds(args.seed, device)
    print("device:", device)

    if args.synthetic or args.smoke:
        train_loader, val_loader = make_synthetic_loaders(
            n_train=500 if args.smoke else 2000,
            n_test=200 if args.smoke else 500,
            batch_size=args.batch_size,
        )
    else:
        train_loader = get_cifar_loader(
            batch_size=args.batch_size, train=True, shuffle=True, n_items=args.n_items
        )
        val_loader = get_cifar_loader(
            batch_size=args.batch_size, train=False, shuffle=False, n_items=args.n_items
        )
    criterion = nn.CrossEntropyLoss()

    configs = [
        ("VGG_A", VGG_A()),
        ("VGG_A_BatchNorm", VGG_A_BatchNorm()),
    ]

    histories = []
    summary = {}

    for tag, model in configs:
        print(f"\n=== {tag} | params={get_number_of_parameters(model):,} ===")
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        hist = train_one_run(
            model,
            optimizer,
            criterion,
            train_loader,
            val_loader,
            device,
            epochs_n=args.epochs,
            record_step_loss=False,
            tag=tag.lower(),
        )
        histories.append(hist)
        summary[tag] = {
            "params": get_number_of_parameters(model),
            "best_val_acc": hist["best_val_acc"],
            "final_train_acc": hist["train_acc_curve"][-1],
            "final_val_acc": hist["val_acc_curve"][-1],
        }
        print(f"{tag} best val acc: {hist['best_val_acc']:.4f}")

    out_fig = FIGURES_DIR / "vgg_bn_compare_curves.png"
    plot_training_comparison(histories, out_fig)
    save_json(summary, RESULTS_DIR / "vgg_bn_compare_summary.json")
    print(f"\nSaved curves -> {out_fig}")
    print(f"Saved summary -> {RESULTS_DIR / 'vgg_bn_compare_summary.json'}")


if __name__ == "__main__":
    main()
