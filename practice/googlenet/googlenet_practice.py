"""GoogLeNet 练习骨架（d2l-zh 第 7.4 章）

配套文件：
  - GUIDE.md   : 操作指引（先读它！按任务 1-6 顺序完成所有 TODO）
  - solution.py: 参考答案（建议全部写完后再对照）

用法：
  python googlenet_practice.py            # 完整训练（GPU 约 10-20 分钟）
  python googlenet_practice.py --smoke    # 快速验证模式（1 epoch + 少量 batch）
"""
import argparse
import os
import time

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import FashionMNIST

DATA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BATCH_SIZE = 128


# ================================================================ 任务 1a
class Inception(nn.Module):
    """Inception 块：四条并行路径 + 通道维拼接。

    参数：
      in_channels: 输入通道数
      c1         : 路径 1（单个 1x1 卷积）的输出通道数
      c2         : 路径 2 的 (1x1 降维通道, 3x3 输出通道) 元组
      c3         : 路径 3 的 (1x1 降维通道, 5x5 输出通道) 元组
      c4         : 路径 4（3x3 maxpool 后接 1x1 卷积）的输出通道数

    四条路径（padding 要保证输出高宽与输入一致，否则最后拼接报错）：
      路径 1: 1x1 conv -> ReLU
      路径 2: 1x1 conv -> ReLU -> 3x3 conv(padding=1) -> ReLU
      路径 3: 1x1 conv -> ReLU -> 5x5 conv(padding=2) -> ReLU
      路径 4: 3x3 maxpool(stride=1, padding=1) -> 1x1 conv -> ReLU

    forward：四条路径并行计算，最后沿通道维拼接返回。
    """

    def __init__(self, in_channels, c1, c2, c3, c4, **kwargs):
        super().__init__(**kwargs)
        # TODO(任务1a): 定义四条路径的卷积/池化层
        # 提示：路径 4 的 maxpool 不改变通道数，其后 1x1 卷积的输入通道是 in_channels
        raise NotImplementedError("任务 1a 尚未完成，先读 GUIDE.md")

    def forward(self, x):
        # TODO(任务1a): 四条路径并行计算 + torch.cat 沿 dim=1 拼接
        raise NotImplementedError("任务 1a 尚未完成")


# ================================================================ 任务 1b
def build_googlenet(num_classes: int = 10) -> nn.Module:
    """搭建 GoogLeNet（适配 96x96 单通道输入，书 7.4 节的简化设置）。

    结构（每个模块一个 nn.Sequential，最后套一层返回）：
      b1: Conv2d(1, 64, kernel_size=7, stride=2, padding=3) + ReLU
          + MaxPool2d(kernel_size=3, stride=2, padding=1)
      b2: Conv2d(64, 64, kernel_size=1) + ReLU
          + Conv2d(64, 192, kernel_size=3, padding=1) + ReLU
          + MaxPool2d(kernel_size=3, stride=2, padding=1)
      b3: Inception(192, 64, (96,128), (16,32), 32)
          + Inception(256, 128, (128,192), (32,96), 64)
          + MaxPool2d(kernel_size=3, stride=2, padding=1)
      b4: Inception(480, 192, (96,208), (16,48), 64)
          + Inception(512, 160, (112,224), (24,64), 64)
          + Inception(512, 128, (128,256), (24,64), 64)
          + Inception(512, 112, (144,288), (32,64), 64)
          + Inception(528, 256, (160,320), (32,128), 128)
          + MaxPool2d(kernel_size=3, stride=2, padding=1)
      b5: Inception(832, 256, (160,320), (32,128), 128)
          + Inception(832, 384, (192,384), (48,128), 128)
          + AdaptiveAvgPool2d((1, 1)) + Flatten()
      输出: Linear(1024, num_classes)
    """
    # TODO(任务1b): 按顺序拼装
    raise NotImplementedError("任务 1b 尚未完成")


# ================================================================ 任务 2
def check_shapes(net: nn.Module):
    """构造 (1, 1, 96, 96) 随机张量，逐模块前向并打印输出形状。

    验收：对照 GUIDE.md 的「验收形状表」，最后输出应为 (1, 10)。
    注意：b1~b5 是嵌套的 Sequential，迭代打印时整个模块只占一行。
    """
    # TODO(任务2): 逐层前向传播并打印
    raise NotImplementedError("任务 2 尚未完成")


# ================================================================ 任务 3
def load_fashion_mnist(batch_size: int, resize: int = 96):
    """用 torchvision 加载 Fashion-MNIST，图像缩放到 resize x resize。

    返回 (train_iter, test_iter) 两个 DataLoader。
    训练集 shuffle=True，测试集 shuffle=False，num_workers=2。

    会用到：transforms.Compose / transforms.Resize / transforms.ToTensor /
            FashionMNIST / DataLoader
    """
    # TODO(任务3): 构造 transform，加载并包装两个数据集
    raise NotImplementedError("任务 3 尚未完成")


# ================================================================ 任务 4
@torch.no_grad()
def evaluate_accuracy(net: nn.Module, data_iter, device) -> float:
    """返回网络在 data_iter 上的准确率（0~1 的小数）。

    要点：net.eval() 切评估模式；数据 to(device)；逐 batch 累计正确数与总数。
    """
    # TODO(任务4): 实现评估
    raise NotImplementedError("任务 4 尚未完成")


# ================================================================ 任务 5
def train(net, train_iter, test_iter, num_epochs: int, lr: float, device) -> dict:
    """训练网络，返回历史记录。

    返回格式：{"train_loss": [...], "train_acc": [...], "test_acc": [...], "time": 秒}
    每个 epoch：训练并顺带统计 loss / train acc，结束后测一次 test acc。

    要点：nn.CrossEntropyLoss（不要手动 softmax）+ torch.optim.SGD；
          训练前 net.train()；每个 batch 前 zero_grad；
          可选：Xavier 初始化——GoogLeNet 里 Conv2d 和 Linear 都要照顾。
    """
    # TODO(任务5): 实现训练循环
    raise NotImplementedError("任务 5 尚未完成")


# ================================================================ 任务 6
def plot_history(history: dict, save_path: str):
    """用 matplotlib 画 1x2 子图：左 loss 曲线，右 train/test acc 曲线（带图例）。

    保存到 save_path。建议使用英文标签以避免中文乱码。
    """
    # TODO(任务6): 绘图并保存
    raise NotImplementedError("任务 6 尚未完成")


# ================================================================ 主流程
def main():
    parser = argparse.ArgumentParser(description="GoogLeNet 练习（d2l-zh 7.4）")
    parser.add_argument("--smoke", action="store_true",
                        help="快速验证模式：1 epoch + 少量 batch")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    net = build_googlenet()
    check_shapes(net)  # 任务 2 没通过时会在这一步报错，不要急着往下走

    num_epochs = 1 if args.smoke else 10
    lr = 0.1  # 书 7.4 节使用的学习率
    train_iter, test_iter = load_fashion_mnist(BATCH_SIZE, resize=96)

    if args.smoke:
        from itertools import islice
        train_iter = list(islice(train_iter, 3))
        test_iter = list(islice(test_iter, 2))
        print("快速验证模式：训练集只取前 3 个 batch，测试集前 2 个 batch")

    history = train(net, train_iter, test_iter, num_epochs, lr, device)
    print(f"\n总耗时: {history['time']:.1f}s | 最终 test acc: {history['test_acc'][-1]:.3f}")

    plot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "training_curve.png")
    plot_history(history, plot_path)
    print(f"训练曲线已保存到: {plot_path}")


if __name__ == "__main__":
    main()
