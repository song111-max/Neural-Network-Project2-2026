"""Merge E1-E6 summary JSON files into all_experiments_summary.json."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "part1_cifar"
NAMES = [
    "E1_baseline",
    "E2_wider",
    "E3_label_smooth",
    "E4_leaky_relu",
    "E5_sgd_momentum",
    "E6_best",
]

data = [json.loads((R / f"{n}_summary.json").read_text(encoding="utf-8")) for n in NAMES]
(R / "all_experiments_summary.json").write_text(
    json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
)
for d in data:
    print(f"  {d['name']}: epochs={d['epochs']}, best_test_acc={d['best_test_acc']:.4f}")
print(f"Wrote {R / 'all_experiments_summary.json'}")
