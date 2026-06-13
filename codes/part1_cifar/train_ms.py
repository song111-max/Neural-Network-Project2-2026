"""MindSpore training entry for Ascend NPU.

Usage on Ascend cluster:
  python train_ms.py --device-target Ascend --epochs 50
"""

import argparse
import json
import os
from pathlib import Path

try:
    import mindspore as ms
    from mindspore import Model, nn, context
    from mindspore.dataset import vision, transforms as ms_transforms
    from mindspore.dataset.vision import Inter
    import mindspore.dataset as ds
except ImportError as exc:
    raise SystemExit(
        "MindSpore not installed. Run this script on the Ascend cluster.\n"
        "Local fallback: use part1_cifar/train.py (PyTorch)."
    ) from exc

from model_ms import CIFARNetMS

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "part1_cifar_ms"
DATA_DIR = ROOT / "codes" / "data"


def create_dataset(data_dir, train=True, batch_size=128):
    ds.config.set_seed(2020)
    if train:
        dataset = ds.Cifar10Dataset(str(data_dir), usage="train", shuffle=True)
        trans = [
            vision.RandomCrop(32, padding=4),
            vision.RandomHorizontalFlip(),
            vision.Rescale(1.0 / 255.0, 0.0),
            vision.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
            vision.HWC2CHW(),
        ]
    else:
        dataset = ds.Cifar10Dataset(str(data_dir), usage="test", shuffle=False)
        trans = [
            vision.Rescale(1.0 / 255.0, 0.0),
            vision.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
            vision.HWC2CHW(),
        ]
    dataset = dataset.map(operations=trans, input_columns="image")
    dataset = dataset.batch(batch_size, drop_remainder=False)
    return dataset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--device-target", default="Ascend", choices=["Ascend", "GPU", "CPU"])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--data-dir", type=str, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)

    data_dir = args.data_dir or str(DATA_DIR)
    train_ds = create_dataset(data_dir, train=True, batch_size=args.batch_size)
    test_ds = create_dataset(data_dir, train=False, batch_size=args.batch_size)

    network = CIFARNetMS(widths=(64, 128, 256), num_blocks=1)
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")
    opt = nn.AdamWeightDecay(network.trainable_params(), learning_rate=args.lr, weight_decay=1e-4)
    model = Model(network, loss_fn, opt, metrics={"acc": nn.Accuracy()})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = RESULTS_DIR / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    print(f"Training on {args.device_target} for {args.epochs} epochs ...")
    from mindspore.train.callback import LossMonitor

    model.train(args.epochs, train_ds, callbacks=[LossMonitor()], dataset_sink_mode=True)
    acc = model.eval(test_ds, dataset_sink_mode=False)

    summary = {
        "device_target": args.device_target,
        "epochs": args.epochs,
        "test_metrics": acc,
    }
    ms.save_checkpoint(network, str(ckpt_dir / "cifar_net_ms_best.ckpt"))
    with open(RESULTS_DIR / "train_ms_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print("Done:", summary)


if __name__ == "__main__":
    main()
