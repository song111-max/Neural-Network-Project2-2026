"""Train CIFAR-10 CNN (PyTorch) with ablation experiments for Part 1."""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

PART1_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PART1_DIR))

from model import build_model, count_parameters

PJ2_ROOT = PART1_DIR.parents[1]  # .../PJ2（part1_cifar 上溯两级）
RESULTS_DIR = PJ2_ROOT / "results" / "part1_cifar"
FIGURES_DIR = RESULTS_DIR / "figures"
CHECKPOINTS_DIR = RESULTS_DIR / "checkpoints"
DATA_DIR = PJ2_ROOT / "codes" / "data"


class LabelSmoothingCE(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, target):
        n_class = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (n_class - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))


def get_loaders(batch_size=128, num_workers=0, synthetic=False):
    if synthetic:
        n_train, n_test = 2000, 500
        train_x = torch.randn(n_train, 3, 32, 32)
        train_y = torch.randint(0, 10, (n_train,))
        test_x = torch.randn(n_test, 3, 32, 32)
        test_y = torch.randint(0, 10, (n_test,))
        from torch.utils.data import TensorDataset

        train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(TensorDataset(test_x, test_y), batch_size=batch_size, shuffle=False)
        return train_loader, test_loader

    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    test_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]
    )
    train_set = datasets.CIFAR10(str(DATA_DIR), train=True, download=True, transform=train_tf)
    test_set = datasets.CIFAR10(str(DATA_DIR), train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader


def get_criterion(name, weight_decay=0.0):
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "label_smooth":
        return LabelSmoothingCE(0.1)
    if name == "l2_ce":
        # L2 handled via optimizer weight_decay
        return nn.CrossEntropyLoss()
    raise ValueError(name)


def get_optimizer(name, model, lr, weight_decay=0.0):
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(name)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total


def train_experiment(exp_cfg, epochs=30, batch_size=128, lr=1e-3, smoke=False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    if smoke:
        epochs = 2
        batch_size = 64

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2020)
    train_loader, test_loader = get_loaders(batch_size=batch_size, synthetic=exp_cfg.get("_synthetic", False))

    model = build_model(exp_cfg["model"]).to(device)
    wd = exp_cfg.get("weight_decay", 0.0)
    criterion = get_criterion(exp_cfg.get("loss", "ce"))
    optimizer = get_optimizer(exp_cfg.get("optimizer", "adamw"), model, lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_losses, test_losses = [], []
    train_accs, test_accs = [], []
    best_acc = 0.0
    best_state = None
    t0 = time.time()

    for epoch in tqdm(range(epochs), desc=exp_cfg["name"]):
        model.train()
        ep_loss = 0.0
        ep_correct = 0
        ep_total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * x.size(0)
            ep_correct += (logits.argmax(1) == y).sum().item()
            ep_total += x.size(0)
        scheduler.step()

        tr_loss = ep_loss / ep_total
        tr_acc = ep_correct / ep_total
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        train_losses.append(tr_loss)
        test_losses.append(te_loss)
        train_accs.append(tr_acc)
        test_accs.append(te_acc)
        if te_acc > best_acc:
            best_acc = te_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.time() - t0
    tag = exp_cfg["name"]
    if best_state is not None:
        torch.save(best_state, CHECKPOINTS_DIR / f"{tag}_best.pt")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(train_losses, label="train")
    ax[0].plot(test_losses, label="test")
    ax[0].set_title(f"{tag} loss")
    ax[0].legend()
    ax[1].plot(train_accs, label="train")
    ax[1].plot(test_accs, label="test")
    ax[1].set_title(f"{tag} acc")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{tag}_curves.png", dpi=150)
    plt.close(fig)

    result = {
        "name": tag,
        "params": int(count_parameters(model)),
        "best_test_acc": float(best_acc),
        "final_test_acc": float(test_accs[-1]),
        "epochs": int(epochs),
        "train_seconds": float(elapsed),
        "config": {k: v for k, v in exp_cfg.items() if not k.startswith("_")},
    }
    with open(RESULTS_DIR / f"{tag}_summary.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


EXPERIMENTS = [
    {
        "name": "E1_baseline",
        "model": {"widths": [32, 64, 128], "activation": "relu", "use_bn": False, "use_dropout": False, "num_blocks": 0},
        "loss": "ce",
        "optimizer": "adamw",
    },
    {
        "name": "E2_wider",
        "model": {"widths": [64, 128, 256], "activation": "relu", "use_bn": True, "use_dropout": False, "num_blocks": 0},
        "loss": "ce",
        "optimizer": "adamw",
    },
    {
        "name": "E3_label_smooth",
        "model": {"widths": [64, 128, 256], "activation": "relu", "use_bn": True, "use_dropout": True, "num_blocks": 0},
        "loss": "label_smooth",
        "optimizer": "adamw",
    },
    {
        "name": "E4_leaky_relu",
        "model": {"widths": [64, 128, 256], "activation": "leaky_relu", "use_bn": True, "use_dropout": True, "num_blocks": 0},
        "loss": "ce",
        "optimizer": "adamw",
    },
    {
        "name": "E5_sgd_momentum",
        "model": {"widths": [64, 128, 256], "activation": "relu", "use_bn": True, "use_dropout": True, "num_blocks": 1},
        "loss": "ce",
        "optimizer": "sgd",
        "weight_decay": 5e-4,
    },
    {
        "name": "E6_best",
        "model": {"widths": [64, 128, 256], "activation": "relu", "use_bn": True, "use_dropout": True, "num_blocks": 1},
        "loss": "label_smooth",
        "optimizer": "adamw",
        "weight_decay": 1e-4,
    },
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--exp", type=str, default="all", help="Experiment name or 'all'")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    exps = EXPERIMENTS
    if args.exp != "all":
        exps = [e for e in EXPERIMENTS if e["name"] == args.exp]
    elif args.smoke:
        exps = [e for e in exps if e["name"] in {"E1_baseline", "E2_wider", "E6_best"}]

    all_results = []
    for exp in exps:
        if args.synthetic:
            exp = dict(exp)
            exp["_synthetic"] = True
        print(f"\n>>> Running {exp['name']}")
        res = train_experiment(exp, epochs=args.epochs, lr=args.lr, smoke=args.smoke)
        all_results.append(res)
        print(f"    params={res['params']:,} best_test_acc={res['best_test_acc']:.4f}")

    with open(RESULTS_DIR / "all_experiments_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved summaries under {RESULTS_DIR}")


if __name__ == "__main__":
    main()
