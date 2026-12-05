# 7.4 含并行连结的网络（GoogLeNet）练习指引

> 目标：不使用 d2l 库，只用 PyTorch 官方 API（torch / torchvision）+ matplotlib，
> 通过「Inception 块」搭建网络，体会**并行连结**与**通道拼接**的设计，在 Fashion-MNIST 上完成分类。
>
> 配套文件：
> - `googlenet_practice.py` —— 你要填的骨架代码（所有 TODO 都是你的练习题）
> - `solution.py` —— 参考答案（**强烈建议全部写完再对照**）
>
> 运行方式：
> ```bash
> python googlenet_practice.py            # 完整训练（GPU 约 10-20 分钟）
> python googlenet_practice.py --smoke    # 快速验证模式（1 epoch，少量 batch）
> ```

---

## 和 AlexNet / VGG / NiN 练习的区别（先读这个）

前三章 networks 一直在回答「多深的网络、多大的卷积核」；GoogLeNet 的回答是：
**别挑了，把不同大小的卷积核并行摆在一起，让网络自己学该依赖哪一种**。两个核心考察点：

1. **Inception 块 = 四条并行路径**：
   - 路径 1：单个 1×1 卷积；
   - 路径 2：1×1 降维 → 3×3 卷积；
   - 路径 3：1×1 降维 → 5×5 卷积；
   - 路径 4：3×3 最大池化 → 1×1 卷积。
   四条路径用 padding 保证输出高宽一致，最后**沿通道维拼接**（`torch.cat(..., dim=1)`），
   输出通道数 = 四条路径输出通道数之和。
2. **1×1 卷积当「降维阀门」**：3×3 和 5×5 之前先用 1×1 把通道数压下来
   （如 96/192=1/2、16/192=1/12），大幅降低大核卷积的计算量——NiN 的 1×1 思想换个用法。

整体结构沿用之前的老朋友：开头像 AlexNet/LeNet（大核卷积起手），块间用 MaxPool 降维，
结尾像 NiN（全局平均池化替代笨重的全连接，只在最后留一个 `Linear`）。
本练习按书 7.4 节的设置，把输入从 224 降到 **96×96** 以缩短训练时间。

任务划分和之前完全一样，核心是写好两块代码：
- 任务 1a：实现 `Inception` 块（`__init__` 定义四条路径 + `forward` 并行计算并拼接）
- 任务 1b：实现 `build_googlenet`（拼装 b1~b5 五个模块）

其余任务（数据加载、评估、训练、画图）和前三份练习完全一样——
写过 AlexNet / VGG / NiN 的话，任务 3~6 可以直接参考自己的实现。

---

## 准备工作

1. 确认环境有 `torch`、`torchvision`、`matplotlib`（本练习不需要其他第三方库）。
2. 运行下面一行，确认设备情况：
   ```python
   python -c "import torch; print(torch.cuda.is_available())"
   ```
   - 输出 `True`：完整训练无压力。
   - 输出 `False`：先用 `--smoke` 模式验证代码正确性，完整训练会非常慢。
3. 通读一遍 `googlenet_practice.py` 的 `main()`，了解任务之间的调用关系。

---

## 任务 1：实现 Inception 块和网络（`Inception` + `build_googlenet`）

### 1a. `Inception(in_channels, c1, c2, c3, c4)`

`c1` 是路径 1 的输出通道数；`c2`、`c3` 是**二元组** `(1×1 降维通道, 大核输出通道)`；
`c4` 是路径 4 的输出通道数。

四条路径（注意 padding，保证输出高宽与输入一致，否则最后拼不起来）：

| 路径 | 结构 | padding / stride |
|------|------|------------------|
| 1 | 1×1 conv → ReLU | — |
| 2 | 1×1 conv → ReLU → 3×3 conv → ReLU | 3×3 用 padding=1 |
| 3 | 1×1 conv → ReLU → 5×5 conv → ReLU | 5×5 用 padding=2 |
| 4 | 3×3 MaxPool → 1×1 conv → ReLU | pool 用 stride=1, padding=1 |

`forward` 里四条路径**并行**计算，最后 `torch.cat((p1, p2, p3, p4), dim=1)`。

**易错点**：路径 4 的池化**不改变通道数**，所以池化后面那个 1×1 卷积的
输入通道是 `in_channels`，不是 `c4`。

**思考题**：为什么 5×5 卷积前要先过 1×1？算一笔账——
输入 192 通道时，直接 5×5×192→32 与先 1×1 压到 16 再 5×5×16→32，
参数量差多少倍？（答案方向：约 12 倍，书里 c3 的降维比例 16/192=1/12 就是这么来的。）

### 1b. `build_googlenet(num_classes=10)`

按模块拼装（每个模块一个 `nn.Sequential`，最后再套一层），适配 **96×96** 输入：

| 模块 | 结构 | 输出通道 |
|------|------|----------|
| b1 | Conv2d(1→64, k=7, s=2, p=3) + ReLU + MaxPool(k=3, s=2, p=1) | 64 |
| b2 | Conv2d(64→64, k=1) + ReLU + Conv2d(64→192, k=3, p=1) + ReLU + MaxPool(同上) | 192 |
| b3 | `Inception(192, 64, (96,128), (16,32), 32)` + `Inception(256, 128, (128,192), (32,96), 64)` + MaxPool | 480 |
| b4 | 5 个 Inception（见下表）+ MaxPool | 832 |
| b5 | `Inception(832, 256, (160,320), (32,128), 128)` + `Inception(832, 384, (192,384), (48,128), 128)` + GAP + Flatten | 1024 |
| 输出 | `Linear(1024, num_classes)` | 10 |

b4 的 5 个 Inception（通道数分配的思路和 b3 一致，比例来自原论文的实验）：

| # | 参数 | 输出通道 |
|---|------|----------|
| 1 | `Inception(480, 192, (96,208), (16,48), 64)` | 512 |
| 2 | `Inception(512, 160, (112,224), (24,64), 64)` | 512 |
| 3 | `Inception(512, 128, (128,256), (24,64), 64)` | 512 |
| 4 | `Inception(512, 112, (144,288), (32,64), 64)` | 528 |
| 5 | `Inception(528, 256, (160,320), (32,128), 128)` | 832 |

每个 MaxPool 都是 `kernel_size=3, stride=2, padding=1`。

**验收标准**：函数返回一个 `nn.Sequential`，不报错即可进入任务 2（形状检查会兜底）。

---

## 任务 2：形状自检（`check_shapes`）

构造一个形状为 `(1, 1, 96, 96)` 的随机张量，逐模块前向传播并打印输出形状。
注意：b1~b5 是嵌套的 `Sequential`，迭代打印时整个模块只占一行（显示的是模块跑完后的形状）。

**验收形状表**（对照你的打印输出）：

| 模块 | 输出形状 |
|------|----------|
| 输入 | (1, 1, 96, 96) |
| b1 | (1, 64, 24, 24) |
| b2 | (1, 192, 12, 12) |
| b3 | (1, 480, 6, 6) |
| b4 | (1, 832, 3, 3) |
| b5 | (1, 1024, 1, 1) |
| Linear | (1, 10) |

**思考题**：从 96 到 1，空间被整除了多少倍？分别归功于哪几层？
（提示：卷积 stride=2 一次、MaxPool 三次 → 2⁴=16；最后 GAP 把 3×3 压成 1×1。）

---

## 任务 3：数据加载（`load_fashion_mnist`）

和之前的练习完全一样，只是 `resize=96`（书 7.4 节为缩短训练把 224 降到了 96）。

要点：
1. transform 里用 `transforms.Resize((96, 96))`（传元组保证正方形）；
2. 训练集 DataLoader `shuffle=True`，测试集 `shuffle=False`，`num_workers=2`。

**验收标准**：取一个 batch，`X.shape` 应为 `(128, 1, 96, 96)`。

---

## 任务 4：评估函数（`evaluate_accuracy`）

与之前练习完全相同：
- `@torch.no_grad()` + `net.eval()`（本网络没有 Dropout/BatchNorm，但保持好习惯）；
- 逐 batch 累计正确数与总数，数据 `to(device)`。

**验收标准**：随机初始化的网络评估准确率应接近 0.1。

---

## 任务 5：训练循环（`train`）

与之前练习相同：`nn.CrossEntropyLoss`（不要手动 softmax）+ `torch.optim.SGD`，
每个 epoch 训练 + 顺带统计 train loss/acc，结束测一次 test acc。

可选加分项：Xavier 初始化——GoogLeNet 里有 `nn.Conv2d` **和** `nn.Linear`，两种都要照顾。

返回格式：`{"train_loss": [...], "train_acc": [...], "test_acc": [...], "time": 秒}`

**验收标准**：`--smoke` 模式下 1 epoch 跑完不报错，train acc 明显高于 0.1。

---

## 任务 6：绘制训练曲线（`plot_history`）

与之前练习相同：1×2 子图，左 loss、右 train/test acc（带图例），保存为 `training_curve.png`。

---

## 全部完成后：正式训练

```bash
python googlenet_practice.py
```

**预期结果**（GPU + 完整 10 epochs，lr=0.1，与书 7.4 节一致）：
- test acc 约在 **0.92~0.95**（输入只有 96×96，训练比 VGG/NiN 的 224 版本快得多）；
- 收敛很快：第 1 个 epoch 结束时 test acc 通常已到 0.85 以上；
- loss 从 ~1.0 快速降到 0.3 以下。

如果 test acc 明显低于 0.85：检查 Inception 各路径的 padding、池化支路 1×1 卷积的
输入通道、`c2`/`c3` 是否按元组传入、学习率是否被改动。

---

## 进阶挑战（选做，对应书上练习）

1. **参数量对比**（书 7.4 练习 3）：打印 `sum(p.numel() for p in net.parameters())`，
   对比 GoogLeNet 与 AlexNet / VGG / NiN（你之前的 solution）。
   GoogLeNet 参数量应远小于 AlexNet——体会「1×1 降维 + GAP 替代全连接」砍参数的威力。
2. **最小图像尺寸**（书 7.4 练习 2）：GoogLeNet 能接受的最小输入是多少？
   提示：逐层数一数空间被除以 2 的次数，以及第一个 7×7 卷积、各池化层对输入尺寸的隐含要求。
3. **加批量规范化**（书 7.4 练习 1a，预习 7.5 节）：给 Inception 里每个卷积后面
   插一层 `nn.BatchNorm2d`，重新训练，对比收敛速度和最终精度。
4. **残差连接**（书 7.4 练习 1d，预习 7.6 节）：把两个相邻 Inception 块用
   `x + f(x)` 的方式连起来（通道数不一致时需要对 `x` 做 1×1 卷积调整），体会 ResNet 的动机。
5. **调参实验**：试试 lr=0.05 / 0.2，或把 epoch 提到 20，观察 test acc 与过拟合迹象。

---

## 常见坑（只提醒现象，不解法）

- `cat` 时报尺寸不匹配 → 检查四条路径的 padding：3×3 用 1、5×5 用 2、pool 用 (1,1)，
  漏一个都会导致高宽对不上。
- 报通道数不匹配且指向路径 4 → 池化不改通道，池化后的 1×1 卷积输入是 `in_channels`。
- `c2`/`c3` 相关报错 → 它们是**元组** `(降维通道, 输出通道)`，别拆成两个 int 参数。
- `torch.cat` 报错 → 确认传的是 `(p1, p2, p3, p4)` 元组、`dim=1`（通道维）。
- b3 第一个 Inception 报输入通道错 → 它的 `in_channels` 是 b2 的输出 192，不是 64。
- 形状检查 b1 后不是 24×24 → 检查 7×7 卷积 stride=2/padding=3 和 MaxPool 的
  stride=2/padding=1 是否写对。
- 训练很慢 → 输入已是 96×96，若还是慢，先用 `--smoke` 验证代码，再检查是否误用了 224。
