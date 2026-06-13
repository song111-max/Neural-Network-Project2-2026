"""Run Part 1 ablation experiments (PyTorch)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    py = sys.executable
    subprocess.check_call([py, "train.py", "--epochs", "30"], cwd=ROOT)
    subprocess.check_call([py, "visualize.py"], cwd=ROOT)


if __name__ == "__main__":
    main()
