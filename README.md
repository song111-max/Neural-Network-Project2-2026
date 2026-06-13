# Project 2 — CIFAR-10 + Batch Normalization

## 目录结构

```
PJ2/
├── codes/
│   ├── part1_cifar/     # CIFAR-10 自建网络（PyTorch 本地 / MindSpore 昇腾）
│   └── part2_bn/        # VGG-A 有/无 BN + loss landscape
├── results/             # 训练曲线、checkpoint、图表
├── codes/data/          # CIFAR-10 自动下载目录
└── report/PJ2报告.md
```

## 环境

```bash
cd PJ2
pip install -r requirements.txt
```

昇腾集群上 Part 1 使用 MindSpore：

```bash
cd codes/part1_cifar
python train_ms.py --device-target Ascend --epochs 50
```

## 运行命令

### Part 2 — VGG 对比

```bash
cd codes/part2_bn
python train_compare.py --epochs 20          # 全量
python train_compare.py --smoke              # 快速验证
```

### Part 2 — Loss landscape

```bash
python loss_landscape.py --epochs 5 --n-items 5000
python loss_landscape.py --smoke
```

### Part 1 — 消融实验（PyTorch，本地 CPU）

```bash
cd codes/part1_cifar
python train.py --epochs 30                  # 全部 E1–E6
python train.py --exp E6_best --epochs 30    # 仅最佳配置
python train.py --smoke
python visualize.py
```

