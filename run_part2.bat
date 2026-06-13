@echo off
cd /d "%~dp0codes\part2_bn"
python train_compare.py --epochs 20
python loss_landscape.py --epochs 5 --n-items 5000
pause
