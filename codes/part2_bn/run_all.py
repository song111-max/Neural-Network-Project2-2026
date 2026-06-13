"""Run all Part 2 experiments sequentially."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(cmd):
    print("\n>>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    py = sys.executable
    run([py, "train_compare.py", "--epochs", "20"])
    run([py, "loss_landscape.py", "--epochs", "5", "--n-items", "5000"])


if __name__ == "__main__":
    main()
