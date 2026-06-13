@echo off
cd /d "%~dp0codes\part1_cifar"
python train.py --epochs 30
python visualize.py
pause
