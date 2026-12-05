"""NiN 练习骨架（d2l-zh 第 7.3 章）

配套文件：
  - GUIDE.md   : 操作指引（先读它！按任务 1-6 顺序完成所有 TODO）
  - solution.py: 参考答案（建议全部写完后再对照）

用法：
  python nin_practice.py            # 完整训练（GPU 约 15-30 分钟）
  python nin_practice.py --smoke    # 快速验证模式（1 epoch + 少量 batch）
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
def nin_block(in_channels, out_channels, kernel_size, strides, padding) -> nn.Module:
    """实现一个 NiN 块（网络中的网络）。

    结构：1 个普通卷积 + ReLU + 2 个 1x1 卷积（各接 ReLU）。
      - 第一个卷积：Conv2d(in_channels, out_channels, kernel_size, strides, padding)
      - 后面两个卷积：kernel_size=1，输入/输出通道都是 out_channels（逐像素全连接）
      - 三个卷积后面都要接 ReLU

    提示：返回 nn.Sequential(...)。
    """
    # TODO(任务1a): 把上面的结构翻译成 nn.Sequential
    raise NotImplementedError("任务 1a 尚未完成，先读 GUIDE.md")


# ================================================================ 任务 1b
def build_nin(num_classes: int = 10) -> nn.Module:
    """用 NiN 块搭建完整网络（适配 224x224 单通道输入）。

    结构（按顺序）：
      1. nin_block(1, 96, 11, strides=4, padding=0) + MaxPool2d(3, 2)
      2. nin_block(96, 256, 5, strides=1, padding=2) + MaxPool2d(3, 2)
      3. nin_block(256, 384, 3, strides=1, padding=1) + MaxPool2d(3, 2)
      4. Dropout(0.5)
      5. nin_block(384, num_classes, 3, strides=1, padding=1)  # 输出通道 = 类别数
      6. AdaptiveAvgPool2d((1, 1))  # 全局平均池化，替代全连接层
      7. Flatten()                  # 输出 (N, num_classes)

    注意：整个网络没有 Linear 层！
    """
    # TODO(任务1b): 按顺序拼装 nn.Sequential
    raise NotImplementedError("任务 1b 尚未完成")


# ================================================================ 任务 2
def check_shapes(net: nn.Module):
    """构造 (1, 1, 224, 224) 随机张量，逐层前向并打印每层类名与输出形状。

    验收：对照 GUIDE.md 的「验收形状表」，最后一层输出应为 (1, 10)。
    """
    # TODO(任务2): 逐层前向传播并打印
    raise NotImplementedError("任务 2 尚未完成")


# ================================================================ 任务 3
def load_fashion_mnist(batch_size: int, resize: int = 224):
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

    要点：net.eval() 切评估模式（关闭 Dropout）；数据 to(device)；
          逐 batch 累计正确数与总数。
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
          可选：Xavier 初始化——NiN 只有 Conv2d，只需照顾 nn.Conv2d。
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
    parser = argparse.ArgumentParser(description="NiN 练习（d2l-zh 7.3）")
    parser.add_argument("--smoke", action="store_true",
                        help="快速验证模式：1 epoch + 少量 batch")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    net = build_nin()
    check_shapes(net)  # 任务 2 没通过时会在这一步报错，不要急着往下走

    num_epochs = 1 if args.smoke else 10
    lr = 0.1  # 书 7.3 节使用的学习率
    train_iter, test_iter = load_fashion_mnist(BATCH_SIZE, resize=224)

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
