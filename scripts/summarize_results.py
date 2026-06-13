"""Merge result JSON files into one summary for local reference."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(path):
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    summary = {
        "part1": load(RESULTS / "part1_cifar" / "all_experiments_summary.json"),
        "part2_bn_compare": load(RESULTS / "part2_bn" / "vgg_bn_compare_summary.json"),
        "part2_landscape": load(RESULTS / "part2_bn" / "loss_landscape_summary.json"),
    }
    out = RESULTS / "results_summary.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Wrote", out)


if __name__ == "__main__":
    main()
