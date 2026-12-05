# 7.2 使用块的网络（VGG）练习指引

> 目标：不使用 d2l 库，只用 PyTorch 官方 API（torch / torchvision）+ matplotlib，
> 通过「VGG 块」的组合搭建 VGG-11，在 Fashion-MNIST 上完成分类任务。
>
> 配套文件：
> - `vgg_practice.py` —— 你要填的骨架代码（所有 TODO 都是你的练习题）
> - `solution.py` —— 参考答案（**强烈建议全部写完再对照**）
>
> 运行方式：
> ```bash
> python vgg_practice.py            # 完整训练（GPU 约 10-20 分钟）
> python vgg_practice.py --smoke    # 快速验证模式（1 epoch，少量 batch，CPU 也能跑）
> ```

---

## 和 AlexNet 练习的区别（先读这个）

AlexNet 是把 12 层手写进一个 Sequential；VGG 的思想是「**块（block）的复用**」：
把「若干个 3×3 卷积 + ReLU + 一个 2×2 最大池化」封装成 `vgg_block` 函数，
再用一个**结构表** `conv_arch`（每个元素是 `(卷积层数, 输出通道数)`）循环生成整个卷积部分。

因此本练习的核心任务从「抄结构表」变成了「写两个函数」：
- 任务 1a：实现 `vgg_block`（处理层数和通道的递进关系）
- 任务 1b：实现 `build_vgg`（遍历结构表拼装整网）

其余任务（数据加载、评估、训练、画图）和 AlexNet 练习完全一样——
如果你写过那份练习，任务 3~6 可以直接参考自己的实现。

**关于通道缩减**：完整 VGG-11 的全连接层输入是 25088 维，在 Fashion-MNIST 上
训练很耗内存。书 7.2 节的做法是把每个块的输出通道数除以 4（`channel_ratio=4`），
本练习的主流程也采用这一设定（骨架已写好）。

---

## 准备工作

1. 确认环境有 `torch`、`torchvision`、`matplotlib`（本练习不需要其他第三方库）。
2. 运行下面一行，确认设备情况：
   ```python
   python -c "import torch; print(torch.cuda.is_available())"
   ```
   - 输出 `True`：完整训练无压力。
   - 输出 `False`：先用 `--smoke` 模式验证代码正确性，完整训练会非常慢（可能数小时）。
3. 通读一遍 `vgg_practice.py` 的 `main()`，注意 `CONV_ARCH` 结构表和
   `channel_ratio=4` 的用法。

---

## 任务 1：实现 VGG 块和网络（`vgg_block` + `build_vgg`）

### 1a. `vgg_block(num_convs, in_channels, out_channels)`

一个 VGG 块 = `num_convs` 个「3×3 卷积（padding=1）+ ReLU」+ 1 个「2×2 最大池化（stride=2）」。

要点：
- 卷积核**全部是 3×3、padding=1**——这是 VGG 与 AlexNet 最大的结构差异：
  用多个小卷积核堆叠替代大卷积核。
- 块内所有卷积的**输出通道都是 `out_channels`**；只有第一个卷积的输入是
  `in_channels`，后面的卷积输入都是前一层输出。用一个循环变量递进即可。
- 池化放在块的末尾（一个块只池化一次）。

### 1b. `build_vgg(conv_arch, num_classes=10, channel_ratio=1)`

结构表 `conv_arch`（VGG-11）：

| 块 | (卷积层数, 输出通道) | 池化后输出 |
|----|----------------------|-----------|
| 1  | (1, 64)  | 112×112 |
| 2  | (1, 128) | 56×56 |
| 3  | (2, 256) | 28×28 |
| 4  | (2, 512) | 14×14 |
| 5  | (2, 512) | 7×7 |

要做的事：
1. 遍历 `conv_arch`，把每个块的输出通道除以 `channel_ratio`（下取整，
   注意除完不能为 0），逐块调用 1a 的 `vgg_block` 生成卷积部分。
   输入通道从 1 开始，每块之后更新为上一块的输出通道。
2. 把所有卷积块 + `Flatten` + 分类头按顺序放进一个 `nn.Sequential`。
3. 分类头与 AlexNet 相同：两个 `Linear(hidden, 4096)`（各接 ReLU + Dropout(0.5)）
   + 一个输出层。第一个 Linear 的输入维度 = 最后一块的通道数 × 7 × 7
   （**要用算出来的变量，不要硬编码**——因为通道被 ratio 缩减过）。

**验收标准**：函数返回一个 `nn.Sequential`，不报错即可进入任务 2（形状检查会兜底）。

---

## 任务 2：形状自检（`check_shapes`）

构造一个形状为 `(1, 1, 224, 224)` 的随机张量，逐层前向传播并打印每层的
类名和输出形状。

**验收形状表**（对照你的打印输出，通道按 `channel_ratio=4` 缩减后）：

| 层 | 输出形状 |
|----|----------|
| 输入 | (1, 1, 224, 224) |
| Block1 池化后 | (1, 16, 112, 112) |
| Block2 池化后 | (1, 32, 56, 56) |
| Block3 池化后 | (1, 64, 28, 28) |
| Block4 池化后 | (1, 128, 14, 14) |
| Block5 池化后 | (1, 128, 7, 7) |
| Flatten | (1, 6272) |
| FC1 / FC2 | (1, 4096) |
| 输出层 | (1, 10) |

提示：`nn.Sequential` 里嵌套的块也是模块，逐层打印时块整体只占一行，
输出形状仍然能对上表。

**思考题**：池化 5 次，空间尺寸从 224 变到 7——每次池化除以 2，
224 / 2⁵ 正好是 7。如果某个块的卷积 padding 不写 1，第一个出错的位置在哪？
（3×3、padding=0 的卷积每次会把高宽缩小 2，想一想哪个尺寸先对不上。）

---

## 任务 3：数据加载（`load_fashion_mnist`）

用 torchvision 实现 d2l 里 `load_data_fashion_mnist(batch_size, resize=224)` 的功能。

要做的事：
1. 构造 transform：把 28×28 的 PIL 图像缩放到 224×224（**注意怎么保证是正方形**），
   再转成张量。
2. 分别下载/加载训练集（60000 张）和测试集（10000 张）。
3. 包装成 DataLoader：训练集要 shuffle，测试集不需要；`num_workers=2` 可以加速
   读取（Windows 下配合 main 保护使用，骨架里已经写好了）。

会用到的方法（只需知道名字，参数自己查 `help()` 或官方文档）：
`transforms.Compose` / `transforms.Resize` / `transforms.ToTensor` /
`FashionMNIST` / `DataLoader`

**验收标准**：能取到一个 batch，打印 `X.shape` 应为 `(128, 1, 224, 224)`，
`y.shape` 为 `(128,)`。

---

## 任务 4：评估函数（`evaluate_accuracy`）

在给定的 DataLoader 上计算分类准确率（返回 0~1 的小数）。

要点：
- 评估阶段不需要梯度（想想该用哪个装饰器/上下文管理器）。
- 要把网络切到评估模式（Dropout 才会关闭——为什么必须关？想想训练和推理的差异）。
- 逐 batch 累计「预测正确的样本数」和「总样本数」，最后相除。
- 记得把数据 `to(device)`。

**验收标准**：用随机初始化的网络在几个 test batch 上评估，准确率应接近 0.1
（10 类随机猜）。

---

## 任务 5：训练循环（`train`）

自己实现 d2l 的 `train_ch6` 简化版。每个 epoch 做三件事：
1. **训练**：遍历 train_iter，前向 → 算损失 → 反向 → 更新参数。
   损失用 `nn.CrossEntropyLoss`（注意：它内部包含 softmax，**不要**在网络最后
   手动加 softmax）；优化器用 `torch.optim.SGD`。
2. **记录**：训练损失、训练准确率可以在遍历训练集时顺带累计。
3. **验证**：每个 epoch 结束后调用任务 4 的函数测一次 test 准确率。

其他要点：
- 训练开始前把网络切回训练模式。
- 别忘了每个 batch 前清零梯度。
- 用 `time.time()` 记录总耗时，放进返回的 history 里。
- 可选加分项：仿照 d2l 的 `train_ch6`，对卷积层和全连接层做 Xavier 初始化
  （`nn.init.xavier_uniform_`）。不做也能训练，但收敛可能略慢。

返回格式：`{"train_loss": [...], "train_acc": [...], "test_acc": [...], "time": 秒}`

**验收标准**：`--smoke` 模式下 1 epoch 跑完不报错，train acc 明显高于 0.1
（这证明训练在起作用）。

---

## 任务 6：绘制训练曲线（`plot_history`）

用 matplotlib 画一张 1×2 的子图：
- 左：train loss 随 epoch 变化；
- 右：train acc 和 test acc 两条曲线，加图例。

保存为 `training_curve.png`。中文标签在部分系统会显示成方块，建议用英文标签。

**验收标准**：图片生成，两张子图内容正确。

---

## 全部完成后：正式训练

```bash
python vgg_practice.py
```

**预期结果**（GPU + 完整 10 epochs，通道缩减 ratio=4，lr=0.05）：
- test acc 约在 **0.90~0.92**（和书中运行结果一致，比 AlexNet 的 0.85 更高）；
- 第 1 个 epoch 结束时 test acc 通常已经超过 0.85，之后缓慢爬升；
- loss 从 ~0.5 快速降到 ~0.25 以下。

如果 test acc 明显低于 0.85：检查 `vgg_block` 的通道递进、第一个 Linear 的
输入维度是否算对、学习率是否被改动。

---

## 进阶挑战（选做，对应书上练习）

1. 把 `channel_ratio` 改成 8（更瘦的网络）或 1（完整 VGG-11，注意显存！），
   观察参数量、训练时间和最终精度的变化。
2. 打印 `sum(p.numel() for p in net.parameters())`，对比 ratio=1 与 ratio=4
   的参数量差多少倍；再对比 AlexNet 的参数量。
3. VGG 之所以深而能训练，靠的是 3×3 小卷积核堆叠。试着算一算：
   两层 3×3 卷积的「感受野」相当于几层尺寸的单层卷积？参数量又是多少？
4. 把 LeNet-5 也改写成「块 + 结构表」的写法（块内换成适合 LeNet 的卷积/池化），
   体会这种设计范式的通用性。
5. 把 `num_epochs` 提到 20，观察 test acc 是否还在涨，train/test 曲线有没有分叉。

---

## 常见坑（只提醒现象，不解法）

- Flatten 之后报矩阵维度错误 → 第一个 Linear 的输入维度和最后一次池化输出的
  高×宽×通道数对不上；特别注意通道被 `channel_ratio` 缩减过，硬编码 25088 必错。
- 形状检查时 Block1 池化后尺寸不是 112 → 检查卷积的 padding 是不是 1。
- 块内第二层卷积通道数不对 → 循环里输入通道忘了更新成上一层的输出通道。
- `channel_ratio` 除到通道数为 0 → 用 `max(1, ...)` 兜底。
- Windows 下 DataLoader 卡死或多进程报错 → 确认代码有 `if __name__ == "__main__"`
  保护（骨架已有），或把 `num_workers` 设为 0。
- 训练时 test acc 忽高忽低且 train acc 极高 → 想想哪些层只在训练时生效，
  评估时忘了什么。
