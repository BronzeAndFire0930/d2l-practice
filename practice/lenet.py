"""
6.6 卷积神经网络（LeNet）—— 纯 torch/torchvision 实现（不依赖 d2l 库）

章节脉络：
  1. 用 nn.Sequential 搭出 LeNet-5（两个卷积块 + 三个全连接层）
  2. 逐层打印输出形状，验证结构与书中图 6.6.2 一致
  3. 用 torchvision 加载 Fashion-MNIST
  4. 在 GPU 上训练 10 个 epoch（SGD, lr=0.9），并绘制学习曲线

运行方式（服务器上）：
    python lenet.py
"""

import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import matplotlib.pyplot as plt


# =====================================================================
# 第 1 步：搭建 LeNet
# =====================================================================
# 结构（对应书中图 6.6.1 / 6.6.2）：
#   输入 (1, 28, 28) 单通道图像
#   Conv2d(1->6, 5x5, padding=2)  -> (6, 28, 28)   padding=2 补偿 5x5 卷积核带来的缩小
#   Sigmoid                       -> 90 年代还没有 ReLU，原版用 sigmoid
#   AvgPool2d(2x2, stride=2)      -> (6, 14, 14)   平均汇聚，宽高各减半
#   Conv2d(6->16, 5x5)            -> (16, 10, 10)  不加 padding，宽高各减 4
#   Sigmoid
#   AvgPool2d(2x2, stride=2)      -> (16, 5, 5)
#   Flatten                       -> (400,)        展平成全连接层需要的二维输入
#   Linear(400->120) + Sigmoid
#   Linear(120->84)  + Sigmoid
#   Linear(84->10)                 输出 10 类的 logits（不做 softmax，交给损失函数）
net = nn.Sequential(
    nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Conv2d(6, 16, kernel_size=5), nn.Sigmoid(),
    nn.AvgPool2d(kernel_size=2, stride=2),
    nn.Flatten(),
    nn.Linear(16 * 5 * 5, 120), nn.Sigmoid(),
    nn.Linear(120, 84), nn.Sigmoid(),
    nn.Linear(84, 10))

# ---- 逐层检查输出形状（对应书中"检查模型"部分）----
X = torch.rand(size=(1, 1, 28, 28), dtype=torch.float32)
print("=== 逐层输出形状 ===")
for layer in net:
    X = layer(X)
    print(f"{layer.__class__.__name__:<12} output shape: {tuple(X.shape)}")


# =====================================================================
# 第 2 步：加载 Fashion-MNIST（替代 d2l.load_data_fashion_mnist）
# =====================================================================
def load_data_fashion_mnist(batch_size, resize=None, root="./data"):
    """下载 Fashion-MNIST 并返回训练/测试 DataLoader。

    注意：ToTensor() 会把 [0,255] 的 PIL 图像缩放到 [0,1]，并转成
    (通道, 高, 宽) 的张量，正好是 Conv2d 需要的格式。
    """
    trans = [transforms.ToTensor()]
    if resize:  # 如果需要放大图像（练习里会用到），在最前面插入 Resize
        trans.insert(0, transforms.Resize(resize))
    trans = transforms.Compose(trans)

    train_set = datasets.FashionMNIST(root=root, train=True,
                                      transform=trans, download=True)
    test_set = datasets.FashionMNIST(root=root, train=False,
                                     transform=trans, download=True)
    return (DataLoader(train_set, batch_size, shuffle=True,
                       num_workers=4, pin_memory=True),
            DataLoader(test_set, batch_size, shuffle=False,
                       num_workers=4, pin_memory=True))


# =====================================================================
# 第 3 步：精度评估（替代 d2l.evaluate_accuracy_gpu + d2l.Accumulator）
# =====================================================================
def evaluate_accuracy_gpu(net, data_iter, device=None):
    """在给定数据集上计算模型精度（GPU 版）。

    与 CPU 版的两点区别：
    1. net.eval() 关闭 dropout/batchnorm 等训练期行为（LeNet 没有这两层，
       但养成好习惯）；
    2. 每个批量都要 .to(device) 复制到显存再计算。
    """
    if isinstance(net, nn.Module):
        net.eval()  # 设置为评估模式
        if not device:
            device = next(iter(net.parameters())).device
    # 累加器：正确预测数、总预测数
    correct, total = 0, 0
    with torch.no_grad():  # 评估不需要梯度，省显存又提速
        for X, y in data_iter:
            X, y = X.to(device), y.to(device)
            y_hat = net(X)
            # y_hat.argmax(dim=1) 取每行得分最大的类别索引，与真实标签比较
            correct += (y_hat.argmax(dim=1) == y).sum().item()
            total += y.numel()
    return correct / total


# =====================================================================
# 第 4 步：训练函数（替代 d2l.train_ch6 和 d2l.Animator）
# =====================================================================
def train_ch6(net, train_iter, test_iter, num_epochs, lr, device):
    """用 GPU 训练模型（对应书中 train_ch6）。"""

    # ---- 权重初始化：对所有 Linear 和 Conv2d 层做 Xavier 均匀初始化 ----
    def init_weights(m):
        if type(m) == nn.Linear or type(m) == nn.Conv2d:
            nn.init.xavier_uniform_(m.weight)
    net.apply(init_weights)

    print("training on", device)
    net.to(device)

    optimizer = torch.optim.SGD(net.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()  # 内部含 softmax，所以网络最后一层输出 logits

    # 记录历史，训练完画图（替代 d2l.Animator 的实时动画）
    history = {"epoch": [], "train_loss": [], "train_acc": [], "test_acc": []}

    num_batches = len(train_iter)
    timer_total = 0.0
    for epoch in range(num_epochs):
        # 累加器：训练损失之和、训练准确率之和、样本数
        sum_loss, sum_acc, n_samples = 0.0, 0.0, 0
        net.train()  # 恢复训练模式
        t0 = time.perf_counter()
        for i, (X, y) in enumerate(train_iter):
            optimizer.zero_grad()          # 梯度清零（PyTorch 默认累加梯度）
            X, y = X.to(device), y.to(device)  # 数据搬到显存
            y_hat = net(X)
            l = loss_fn(y_hat, y)
            l.backward()                   # 反向传播求梯度
            optimizer.step()               # SGD 更新参数

            with torch.no_grad():
                # l 是本批量的平均损失，乘以批量大小得到损失之和
                sum_loss += l.item() * X.shape[0]
                sum_acc += (y_hat.argmax(dim=1) == y).sum().item()
                n_samples += X.shape[0]

            # 每个 epoch 打印 5 次中途进度
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                train_l = sum_loss / n_samples
                train_acc = sum_acc / n_samples
                print(f"  epoch {epoch + 1}, batch {i + 1}/{num_batches}: "
                      f"loss {train_l:.3f}, train acc {train_acc:.3f}")

        timer_total += time.perf_counter() - t0
        test_acc = evaluate_accuracy_gpu(net, test_iter, device)
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(sum_loss / n_samples)
        history["train_acc"].append(sum_acc / n_samples)
        history["test_acc"].append(test_acc)

    print(f"\n最终结果: loss {history['train_loss'][-1]:.3f}, "
          f"train acc {history['train_acc'][-1]:.3f}, "
          f"test acc {test_acc:.3f}")
    print(f"{n_samples * num_epochs / timer_total:.1f} examples/sec on {device}")

    # ---- 画学习曲线并保存为图片（替代 d2l.Animator 的实时图）----
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(history["epoch"], history["train_loss"], label="train loss")
    ax.plot(history["epoch"], history["train_acc"], label="train acc")
    ax.plot(history["epoch"], history["test_acc"], label="test acc")
    ax.set_xlabel("epoch")
    ax.set_xlim(1, num_epochs)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig("lenet_history.png", dpi=150, bbox_inches="tight")
    print("学习曲线已保存到 lenet_history.png")


# =====================================================================
# 第 5 步：真正开始训练
# =====================================================================
def try_gpu(i=0):
    """如果存在 GPU 则返回 cuda:i，否则返回 cpu。"""
    if torch.cuda.device_count() >= i + 1:
        return torch.device(f"cuda:{i}")
    return torch.device("cpu")


if __name__ == "__main__":
    device = try_gpu()
    batch_size = 256
    train_iter, test_iter = load_data_fashion_mnist(batch_size)

    lr, num_epochs = 0.9, 10
    train_ch6(net, train_iter, test_iter, num_epochs, lr, device)
