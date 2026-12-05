"""VGG 练习骨架（d2l-zh 第 7.2 章）

配套文件：
  - GUIDE.md   : 操作指引（先读它！按任务 1-6 顺序完成所有 TODO）
  - solution.py: 参考答案（建议全部写完后再对照）

用法：
  python vgg_practice.py            # 完整训练（GPU 约 10-20 分钟）
  python vgg_practice.py --smoke    # 快速验证模式（1 epoch + 少量 batch）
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

# VGG-11 结构表：(该块的卷积层数, 该块的输出通道数)
CONV_ARCH = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))


# ================================================================ 任务 1
def vgg_block(num_convs: int, in_channels: int, out_channels: int) -> nn.Module:
    """实现一个 VGG 块。

    结构：num_convs 个「3x3 卷积(padding=1) + ReLU」+ 1 个「2x2 最大池化(stride=2)」。

    要求：
      - 块内所有卷积的输出通道都是 out_channels
      - 第一个卷积的输入是 in_channels，之后的卷积输入是上一层的输出
      - 池化放在块末尾，一个块只池化一次
    """
    # TODO(任务1a): 用循环构造 nn.Sequential
    raise NotImplementedError("任务 1a 尚未完成，先读 GUIDE.md")


def build_vgg(conv_arch, num_classes: int = 10, channel_ratio: int = 1) -> nn.Module:
    """按结构表 conv_arch 组装 VGG（适配 224x224 单通道输入）。

    要求：
      - 遍历 conv_arch，把每个块的输出通道除以 channel_ratio（不能为 0），
        逐块调用 vgg_block；输入通道从 1 开始，逐块递进
      - 卷积部分之后接 Flatten
      - 分类头：两个 Linear(hidden, 4096)（各接 ReLU + Dropout(0.5)）+ 输出层
      - 第一个 Linear 的输入维度 = 最后一块通道数 x 7 x 7（用变量计算，勿硬编码）
      - 输入形状 (N, 1, 224, 224)
    """
    # TODO(任务1b): 组装整个网络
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
          可选：Xavier 初始化（nn.init.xavier_uniform_）。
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
    parser = argparse.ArgumentParser(description="VGG 练习（d2l-zh 7.2）")
    parser.add_argument("--smoke", action="store_true",
                        help="快速验证模式：1 epoch + 少量 batch")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 与书 7.2 节一致：Fashion-MNIST 上训练完整 VGG-11 显存吃紧，
    # 把每个块的输出通道数除以 4
    net = build_vgg(CONV_ARCH, channel_ratio=4)
    check_shapes(net)  # 任务 2 没通过时会在这一步报错，不要急着往下走

    num_epochs = 1 if args.smoke else 10
    lr = 0.05  # 书 7.2 节使用的学习率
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
