# Project 2 实验报告

宋禹葶 25300740045

**GitHub：** https://github.com/song111-max/Neural-Network-Project2-2026

**CIFAR-10 数据集 [2]：** https://www.cs.toronto.edu/~kriz/cifar.html

**模型权重：** https://www.modelscope.cn/models/TOMOcaki/cifar-pj2-25300740045

---

## 摘要

本实验在 CIFAR-10 上完成 Part 1 六组 CNN 消融与 Part 2 VGG-A ± BatchNorm 对比。Part 1 最优配置 E6 测试准确率为 91.42%（Test Error 8.58%）；Part 2 中 VGG-A_BatchNorm 的 test acc 为 82.73%，较 VGG_A（77.70%）提高 5.0 个百分点。E1–E5 在本地 CPU（PyTorch）上训练 30 epoch；E6 与 Part 2 在华为 ModelArts CPU 环境完成。

## Part 1：CIFAR-10 实验

### 1.1 网络结构

Part 1 采用自建网络 `CIFARNet`，通过 E1–E6 六组实验比较不同结构选择与训练策略。E6 配置为：输入 32×32×3 彩色图像；三个 stage（Conv–BN–ReLU–MaxPool），通道数 64→128→256，经三次池化后特征图为 4×4；一个 BasicBlock 残差模块；全局平均池化、Dropout(0.5) 与全连接层输出 10 类。E1 基线通道为 `[32,64,128]`，不使用 BN、Dropout 与残差；E6 在含残差块的结构上使用 Label Smoothing，优化器为 AdamW。各实验在 filter 宽度、损失函数、激活函数与优化器上的差异见 1.2。

**图 1** CIFARNet 结构示意（E6 配置）

![CIFARNet architecture](../results/part1_cifar/figures/cifarnet_architecture.png)

### 1.2 实验设置

六组实验的变更项如下：

- **E1_baseline**：窄网络，无 BN / Dropout / 残差
- **E2_wider**：加宽通道 + BN
- **E3_label_smooth**：在 E2 基础上加入 Label Smoothing 与 Dropout
- **E4_leaky_relu**：在 E3 基础上将激活函数改为 LeakyReLU
- **E5_sgd_momentum**：加残差块，优化器改为 SGD+momentum（同时改变结构与优化器）
- **E6_best**：残差 + BN + Label Smoothing + AdamW

六组实验共用超参数：Epochs 30，Batch size 128，学习率 1e-3，LR scheduler 为 CosineAnnealingLR（T_max=30），随机种子 2020，数据增强为 RandomCrop(32, padding=4) 与 RandomHorizontalFlip。

### 1.3 结果

完整数值见 `results/part1_cifar/all_experiments_summary.json`。六组实验主要结果如下：

- **E1_baseline**：参数量 94,538；测试准确率 70.07%，测试错误率 29.93%；训练时间 1,149 s
- **E2_wider**：参数量 373,834；测试准确率 83.25%，测试错误率 16.75%；训练时间 2,319 s
- **E3_label_smooth**：参数量 373,834；测试准确率 81.04%，测试错误率 18.96%；训练时间 2,596 s
- **E4_leaky_relu**：参数量 373,834；测试准确率 80.75%，测试错误率 19.25%；训练时间 4,429 s
- **E5_sgd_momentum**：参数量 1,923,914；测试准确率 85.77%，测试错误率 14.23%；训练时间 60,614 s
- **E6_best**（最优）：参数量 1,923,914；测试准确率 **91.42%**，测试错误率 **8.58%**；训练时间 11,595 s

**图 2** 六组测试准确率对比

![ablation bar](../results/part1_cifar/figures/ablation_test_acc_bar.png)

**图 3** 参数量与测试错误率

![error vs params](../results/part1_cifar/figures/test_error_vs_params.png)

参数量由约 9 万增至约 192 万时，Test Error 明显下降，表明性能提升主要来自结构加宽、BN 与残差，而非单纯增加参数。

**图 4** E6 学习曲线

![E6 curves](../results/part1_cifar/figures/E6_best_curves.png)

**图 5** E6 第一层卷积核

![conv filters](../results/part1_cifar/figures/conv_filters_E6.png)

### 1.4 讨论

六组结果中，E2 相对 E1 的提升最为显著：测试准确率由 70.07% 升至 83.25%（约 +13.2 个百分点），Test Error 由 29.93% 降至 16.75%。E1 在 30 epoch 内 test acc 稳定在约 70%，后期曲线波动较大；E2 在通道 `[32,64,128]` 加宽为 `[64,128,256]` 并引入 BN 后，训练 loss 与 test acc 均更为稳定。由于 E2 同时改变了通道宽度与是否使用 BN，该组对比反映的是两项改动的联合效果；从增幅看，BN 对中等深度 CNN 的训练具有明显作用。E3、E4 在 E2 基础上分别加入 Label Smoothing + Dropout 或改用 LeakyReLU，准确率分别为 81.04% 与 80.75%，均未超过 E2，说明在本实验配置下单独增加正则或更换激活函数未能进一步改善泛化。

E5 引入残差块并将优化器改为 SGD（momentum + weight decay），测试准确率为 85.77%，高于 E2 约 2.5 个百分点，但该组同时改变了网络结构与优化器，无法将提升单独归因于 SGD。E5 在本地 CPU 上训练约 16.8 小时（60 614 s），计算开销较大。E6 与 E5 参数量相同（约 192 万），结构均含 BN、Dropout 与一个残差块；E6 采用 AdamW + Label Smoothing（weight decay 1e-4），测试准确率达 91.42%（Test Error 8.58%），为 Part 1 最优结果。E6 在 ModelArts CPU 上完成 30 epoch 训练，总耗时约 3.2 小时（11 595 s，日志中每 epoch 约 390 s），显著短于 E5 的本地训练时间。六组实验共用相同数据增强与超参数，E6 的优势应主要来自 BN、残差、Label Smoothing 与 AdamW 的组合，而非额外的数据增强策略。

本实验存在以下局限：E3 同时改变 Label Smoothing 与 Dropout，E5 同时改变优化器与残差结构，存在变量混杂；E1–E5 在本地 Windows CPU 完成，E6 在 ModelArts CPU 完成，硬件环境不完全一致，跨组对比时应注意可比性。

## Part 2：Batch Normalization

### 2.1 BN 原理

BatchNorm 对每个通道在 mini-batch 上计算均值和方差，归一化后通过可学习的 γ、β 进行仿射变换。训练时使用 batch 统计量，测试时使用 moving average。

$$
\hat{x} = \frac{x - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}, \quad y = \gamma_c \hat{x} + \beta_c
$$

### 2.2 VGG-A 与 VGG-A_BatchNorm

Part 2 实现 VGG_A 与 VGG_A_BatchNorm（`codes/part2_bn/models/vgg.py`）。BN 版在每个卷积层及全连接隐藏层前插入 BatchNorm。参数量分别为 9,750,922 与 9,758,474，二者接近。

训练设置：20 epoch，batch size 128，Adam 优化器，学习率 1e-3，在 ModelArts CPU 上完成。

本实验未从训练集单独划分 validation set，训练过程中以 CIFAR-10 官方 test 集（10 000 张）监控准确率并选取最优 epoch，与课程代码默认设置一致。严格评估时应在 train 内划分 val，test 仅用于最终报告；两模型采用相同划分与训练协议，相对比较仍有效。

**图 6** VGG_A 与 VGG_A_BatchNorm 训练曲线（20 epoch）

![VGG BN compare](../results/part2_bn/figures/vgg_bn_compare_curves.png)

两模型 20 epoch 训练结果：**VGG_A** 最好 test acc 77.70%，最后 train acc 97.00%；**VGG_A_BatchNorm** 最好 test acc 82.73%，最后 train acc 98.43%。

由图 6 可见，VGG_A 自约第 5 epoch 起验证 loss 上升而训练准确率继续提高，出现过拟合；VGG_A_BatchNorm 收敛更快，test acc 达 82.73%，较 VGG_A 提高 5.0 个百分点。两模型参数量接近，性能差异主要来自 BN 对训练稳定性的改善。

### 2.3 Loss landscape 与梯度分析

参考 Santurkar 等人关于 BN 与优化几何的工作 [1]。本节在 5000 张训练样本子集上短训 5 epoch，观察多学习率 loss band 及梯度性质；该设置与 2.2 的 20 epoch 全量训练规模不同，准确率数值不宜直接横向比较，仅用于分析优化行为。

对 VGG_A 与 VGG_A_BatchNorm 分别使用学习率 1e-3、2e-3、1e-4、5e-4 各训练 5 epoch，记录每个 step 的 batch loss，在同一 global step 上取四次运行的 max/min 构成 loss band。沿梯度方向的 loss 变化及梯度扰动指标，在 lr=1e-3、训满 5 epoch 的权重上计算，与 loss band 使用相同训练流程。

**图 7** 多学习率 loss band 对比

![loss landscape](../results/part2_bn/figures/loss_landscape_combined.png)

**图 8** 沿梯度方向的 loss 变化（gradient predictiveness）

![gradient predictiveness](../results/part2_bn/figures/gradient_predictiveness.png)

**图 9** 梯度扰动幅度（maximum gradient difference）

![max grad diff](../results/part2_bn/figures/max_gradient_difference.png)

loss band 平均宽度：VGG_A 为 0.336，VGG_A_BN 为 0.903。

BN 版 loss band 平均宽度（0.903）大于无 BN 版（0.336），但图 7 中 BN 版最低 loss 曲线（橙色实线）下降更快，200 step 末可降至约 0.3–0.5；无 BN 版（蓝色实线）在初始尖峰后长期停留在约 1.5 以上。图 8 中，无 BN 模型沿 ±α 方向 loss 变化幅度较大，BN 版变化更为平缓；图 9 中 BN 版在扰动后梯度变化量整体更小。短训下四个学习率的 test acc 均为 BN 版更高（例如 lr=2e-3 时 38.4% vs 22.8%），与 2.2 中 BN 提升最终准确率的结论一致。

---

## 总结

Part 1 最优结果 E6_best 的测试准确率为 91.42%（Test Error 8.58%）；加宽通道与 BN（E2）带来最大单步提升，残差、Label Smoothing 与 AdamW 的进一步组合使 E6 达到六组最高。Part 2 中 BatchNorm 使 VGG-A 的 test acc 提高 5.0 个百分点；loss band 与梯度分析表明 BN 在短训条件下有利于 loss 下降与梯度稳定。受实验设计与训练环境限制，部分消融结论宜谨慎解读。

---

## 附录：运行命令

见 `README.md`。本地汇总结果：

```bash
cd codes/part1_cifar && python train.py --epochs 30 && python visualize.py
cd ../part2_bn && python train_compare.py --epochs 20 && python loss_landscape.py --epochs 5 --n-items 5000
cd ../.. && python scripts/merge_part1_summaries.py && python scripts/summarize_results.py
```

---

## 参考文献

[1] S. Santurkar et al., “How Does Batch Normalization Help Optimization?” NeurIPS 2018.

[2] A. Krizhevsky, “Learning Multiple Layers of Features from Tiny Images,” 2009.
