"""Upload PJ2 checkpoints to ModelScope. Requires: pip install modelscope-hub && ms login"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PART1_CKPT = ROOT / "results" / "part1_cifar" / "checkpoints"
PART2_CKPT = ROOT / "results" / "part2_bn" / "checkpoints"
REPO_ID = "TOMOcaki/cifar-pj2-25300740045"


def stage_checkpoints(staging: Path):
    """Copy checkpoints into a flat staging tree for upload."""
    part1 = staging / "part1_cifar"
    part2 = staging / "part2_bn"
    part1.mkdir(parents=True)
    part2.mkdir(parents=True)

    missing = []
    for src_dir, dst_dir in [(PART1_CKPT, part1), (PART2_CKPT, part2)]:
        if not src_dir.exists():
            missing.append(str(src_dir))
            continue
        for pt in sorted(src_dir.glob("*.pt")):
            shutil.copy2(pt, dst_dir / pt.name)

    readme = staging / "README.md"
    readme.write_text(
        f"""---
license: mit
---

# PJ2 CIFAR-10 + VGG BN Checkpoints

Student: 宋禹葶 25300740045

## Part 1 (`part1_cifar/`)

| File | Description |
|------|-------------|
| E6_best_best.pt | Best model (91.42% test acc) |
| E1_baseline_best.pt … E5_sgd_momentum_best.pt | Ablation checkpoints |

## Part 2 (`part2_bn/`)

| File | Description |
|------|-------------|
| vgg_a_best.pt | VGG_A 20 epoch (77.70% val acc) |
| vgg_a_batchnorm_best.pt | VGG_A_BatchNorm (82.73% val acc) |

GitHub: https://github.com/song111-max/Neural-Network-Project2-2026
""",
        encoding="utf-8",
    )

    if missing:
        print("WARNING: missing checkpoint dirs:", missing)
    return staging


def main():
    try:
        from modelscope_hub import HubApi
    except ImportError:
        print("Install: pip install modelscope-hub")
        print("Then login: ms login   (or set MODELSCOPE_API_TOKEN)")
        sys.exit(1)

    token = os.environ.get("MODELSCOPE_API_TOKEN") or os.environ.get("MS_TOKEN")
    api = HubApi(token=token) if token else HubApi()

    with tempfile.TemporaryDirectory(prefix="pj2_ckpt_") as tmp:
        staging = Path(tmp) / "upload"
        stage_checkpoints(staging)
        pt_count = len(list(staging.rglob("*.pt")))
        if pt_count == 0:
            print("ERROR: no .pt files found under results/*/checkpoints/")
            sys.exit(1)
        print(f"Uploading {pt_count} checkpoints to {REPO_ID} ...")
        api.upload_folder(
            repo_id=REPO_ID,
            repo_type="model",
            folder_path=str(staging),
            path_in_repo="",
            commit_message="PJ2: Part1 E1-E6 + Part2 VGG checkpoints",
        )
    print("Done:", f"https://www.modelscope.cn/models/{REPO_ID}")


if __name__ == "__main__":
    main()
