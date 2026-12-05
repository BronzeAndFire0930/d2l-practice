"""AlexNet 参考答案（d2l-zh 第 7.1 章）

建议先独立完成 alexnet_practice.py，写完后再对照本文件。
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


# ================================================================ 任务 1
def build_alexnet(num_classes: int = 10) -> nn.Module:
    return nn.Sequential(
        # 卷积块：5 个卷积层 + 3 个最大池化层
        nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=1), nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Conv2d(96, 256, kernel_size=5, padding=2), nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(),
        nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2),
        nn.Flatten(),
        # 分类头：2 个 4096 隐藏层 + 1 个输出层
        nn.Linear(6400, 4096), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(4096, 4096), nn.ReLU(), nn.Dropout(0.5),
        nn.Linear(4096, num_classes),
    )


# ================================================================ 任务 2
def check_shapes(net: nn.Module):
    X = torch.randn(1, 1, 224, 224)
    print(f"{'input':<12} output shape: {tuple(X.shape)}")
    for layer in net:
        X = layer(X)
        print(f"{layer.__class__.__name__:<12} output shape: {tuple(X.shape)}")
    assert tuple(X.shape) == (1, 10), f"输出形状不对: {tuple(X.shape)}"
    print("形状检查通过\n")


# ================================================================ 任务 3
def load_fashion_mnist(batch_size: int, resize: int = 224):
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
    # 可选：Xavier 初始化（d2l 的 train_ch6 默认行为）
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
            # 顺带统计训练集上的指标（此时 Dropout 仍开启，与 d2l 做法一致）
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
    parser = argparse.ArgumentParser(description="AlexNet 参考答案（d2l-zh 7.1）")
    parser.add_argument("--smoke", action="store_true",
                        help="快速验证模式：1 epoch + 少量 batch")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    net = build_alexnet()
    check_shapes(net)

    num_epochs = 1 if args.smoke else 10
    lr = 0.01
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
