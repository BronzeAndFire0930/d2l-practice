"""GoogLeNet 参考答案（d2l-zh 第 7.4 章）

建议先独立完成 googlenet_practice.py，写完后再对照本文件。
与骨架相同的 main() / DATA_ROOT，可直接运行：
  python solution.py            # 完整训练
  python solution.py --smoke    # 快速验证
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
    """Inception 块：四条并行路径，输出沿通道维拼接。

    c1--c4 是每条路径的输出通道数；c2/c3 是 (1x1 降维通道, 大核输出通道) 元组。
    所有路径的 padding 都保证输出高宽与输入一致，最后 torch.cat(dim=1) 拼接。
    """

    def __init__(self, in_channels, c1, c2, c3, c4, **kwargs):
        super().__init__(**kwargs)
        # 线路 1：单个 1x1 卷积
        self.p1_1 = nn.Conv2d(in_channels, c1, kernel_size=1)
        # 线路 2：1x1 卷积降维，再接 3x3 卷积
        self.p2_1 = nn.Conv2d(in_channels, c2[0], kernel_size=1)
        self.p2_2 = nn.Conv2d(c2[0], c2[1], kernel_size=3, padding=1)
        # 线路 3：1x1 卷积降维，再接 5x5 卷积
        self.p3_1 = nn.Conv2d(in_channels, c3[0], kernel_size=1)
        self.p3_2 = nn.Conv2d(c3[0], c3[1], kernel_size=5, padding=2)
        # 线路 4：3x3 最大池化（不改变通道数），再接 1x1 卷积调整通道
        self.p4_1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.p4_2 = nn.Conv2d(in_channels, c4, kernel_size=1)

    def forward(self, x):
        p1 = torch.relu(self.p1_1(x))
        p2 = torch.relu(self.p2_2(torch.relu(self.p2_1(x))))
        p3 = torch.relu(self.p3_2(torch.relu(self.p3_1(x))))
        p4 = torch.relu(self.p4_2(self.p4_1(x)))
        # 在通道维度上连结四条路径的输出（batch, channel, H, W 的 dim=1）
        return torch.cat((p1, p2, p3, p4), dim=1)


# ================================================================ 任务 1b
def build_googlenet(num_classes: int = 10) -> nn.Module:
    b1 = nn.Sequential(
        nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3), nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    )
    b2 = nn.Sequential(
        nn.Conv2d(64, 64, kernel_size=1), nn.ReLU(),
        nn.Conv2d(64, 192, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    )
    b3 = nn.Sequential(
        Inception(192, 64, (96, 128), (16, 32), 32),    # 输出 64+128+32+32=256
        Inception(256, 128, (128, 192), (32, 96), 64),  # 输出 128+192+96+64=480
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    )
    b4 = nn.Sequential(
        Inception(480, 192, (96, 208), (16, 48), 64),    # 512
        Inception(512, 160, (112, 224), (24, 64), 64),   # 512
        Inception(512, 128, (128, 256), (24, 64), 64),   # 512
        Inception(512, 112, (144, 288), (32, 64), 64),   # 528
        Inception(528, 256, (160, 320), (32, 128), 128),  # 832
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
    )
    b5 = nn.Sequential(
        Inception(832, 256, (160, 320), (32, 128), 128),  # 832
        Inception(832, 384, (192, 384), (48, 128), 128),  # 1024
        # 全局平均池化 + 展平：(N, 1024, 3, 3) -> (N, 1024)
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
    )
    return nn.Sequential(b1, b2, b3, b4, b5, nn.Linear(1024, num_classes))


# ================================================================ 任务 2
def check_shapes(net: nn.Module):
    X = torch.randn(1, 1, 96, 96)
    print(f"{'input':<10} output shape: {tuple(X.shape)}")
    for layer in net:
        X = layer(X)
        print(f"{layer.__class__.__name__:<10} output shape: {tuple(X.shape)}")
    assert tuple(X.shape) == (1, 10), f"输出形状不对: {tuple(X.shape)}"
    print("形状检查通过\n")


# ================================================================ 任务 3
def load_fashion_mnist(batch_size: int, resize: int = 96):
    transform = transforms.Compose([
        # 传 (h, w) 元组保证缩放后仍是正方形；只传 int 会按短边缩放
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
    ])
    train_set = FashionMNIST(root=DATA_ROOT, train=True,
                             download=True, transform=transform)
    test_set = FashionMNIST(root=DATA_ROOT, train=False,
                            download=True, transform=transform)
    train_iter = DataLoader(train_set, batch_size=batch_size,
                            shuffle=True, num_workers=2)
    test_iter = DataLoader(test_set, batch_size=batch_size,
                           shuffle=False, num_workers=2)
    return train_iter, test_iter


# ================================================================ 任务 4
@torch.no_grad()
def evaluate_accuracy(net: nn.Module, data_iter, device) -> float:
    net.eval()
    correct, total = 0, 0
    for X, y in data_iter:
        X, y = X.to(device), y.to(device)
        correct += (net(X).argmax(dim=1) == y).sum().item()
        total += y.numel()
    return correct / total


# ================================================================ 任务 5
def train(net, train_iter, test_iter, num_epochs: int, lr: float, device) -> dict:
    # 可选：Xavier 初始化（d2l 的 train_ch6 默认行为）；GoogLeNet 有 Conv2d 和 Linear
    def init_weights(m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
    net.apply(init_weights)
    net.to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "test_acc": []}
    start = time.time()

    for epoch in range(num_epochs):
        net.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0
        for X, y in train_iter:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = net(X)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            # 顺带统计训练集上的指标（与 d2l 做法一致）
            total_loss += loss.item() * y.numel()
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_samples += y.numel()

        train_acc = total_correct / total_samples
        test_acc = evaluate_accuracy(net, test_iter, device)
        history["train_loss"].append(total_loss / total_samples)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)
        print(f"epoch {epoch + 1:2d}/{num_epochs} | "
              f"loss {total_loss / total_samples:.4f} | "
              f"train acc {train_acc:.3f} | test acc {test_acc:.3f}")

    history["time"] = time.time() - start
    return history


# ================================================================ 任务 6
def plot_history(history: dict, save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], marker="o")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Training loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], marker="o", label="train acc")
    axes[1].plot(epochs, history["test_acc"], marker="s", label="test acc")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=120)
    plt.close(fig)


# ================================================================ 主流程
def main():
    parser = argparse.ArgumentParser(description="GoogLeNet 参考答案（d2l-zh 7.4）")
    parser.add_argument("--smoke", action="store_true",
                        help="快速验证模式：1 epoch + 少量 batch")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    net = build_googlenet()
    check_shapes(net)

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
