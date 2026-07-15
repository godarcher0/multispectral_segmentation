多光谱语义分割最小流程
========================

这是一个用于验证项目全流程的轻量实现：

- 输入：4 波段 float32 影像，形状 [4, H, W]
- 标签：3 类 int64 掩膜，形状 [H, W]
- 模型：两层下采样的 Tiny U-Net，默认基础通道数 16
- 数据：几何图形构成的可学习合成数据
- 流程：数据生成 -> 训练/验证 -> checkpoint -> 测试集评估 -> 单图预测

依赖
----

在远程训练环境中安装 requirements.txt 中的依赖。若远程主机已经安装了适配其 CUDA
版本的 PyTorch，只需确认 NumPy 和 Pillow 可用，不要重复覆盖 PyTorch。

快速运行
--------

1. 生成少量合成数据：

   python preprocess.py

   默认输出 48 个训练样本、12 个验证样本、12 个测试样本，每张为 128x128。

2. 训练 Tiny U-Net：

   python train.py --epochs 10 --batch-size 8 --device auto

   输出目录为 outputs/，包含 best.pt、last.pt、config.json 和 history.json。

3. 在测试集上评估：

   python evaluate.py --checkpoint outputs/best.pt --split test

4. 对一个样本预测：

   python predict.py --checkpoint outputs/best.pt --input data/synthetic/test/sample_0000.npz

   输出保存在以样本名创建的独立目录中，例如
   outputs/prediction/sample_0000/，包含 mask.npy、mask.png 和 input_rgb.png。

5. 从断点继续训练（epochs 表示最终总轮数）：

   python train.py --epochs 20 --resume outputs/last.pt

快速冒烟测试
------------

如果只想快速检查流程，可以运行：

   python preprocess.py --size 64 --train-count 8 --val-count 4 --test-count 4
   python train.py --epochs 2 --batch-size 4 --base-channels 8
   python evaluate.py --checkpoint outputs/best.pt

真实数据接入
------------

真实数据只要转换成相同的 npz 契约即可复用后续流程：

- image：float32，[4, H, W]
- mask：int64，[H, W]，类别值为 0、1、2

如果真实数据需要保留 GeoTIFF 的 CRS、仿射变换和 NoData 信息，应扩展 Dataset 直接读取
GeoTIFF，并在预测输出时恢复空间元数据；当前合成数据流程只用于验证训练工程闭环。
