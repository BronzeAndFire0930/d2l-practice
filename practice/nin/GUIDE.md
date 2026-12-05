# 7.3 网络中的网络（NiN）练习指引

> 目标：不使用 d2l 库，只用 PyTorch 官方 API（torch / torchvision）+ matplotlib，
> 通过「NiN 块」搭建网络，并用**全局平均池化**替代全连接层，在 Fashion-MNIST 上完成分类。
>
> 配套文件：
> - `nin_practice.py` —— 你要填的骨架代码（所有 TODO 都是你的练习题）
> - `solution.py` —— 参考答案（**强烈建议全部写完再对照**）
>
> 运行方式：
> ```bash
> python nin_practice.py            # 完整训练（GPU 约 15-30 分钟，NiN 比 VGG 慢）
> python nin_practice.py --smoke    # 快速验证模式（1 epoch，少量 batch，CPU 也能跑）
> ```

---

## 和 AlexNet / VGG 练习的区别（先读这个）

前两次练习的分类头都是「Flatten → 两三个大 Linear → 输出层」，全连接层参数巨大、容易过拟合。
NiN 有两个革命性的改动，也是本练习的核心考察点：

1. **NiN 块 = 网络中的网络**：一个普通卷积后面接**两个 1×1 卷积**，每个卷积后都跟 ReLU。
   $1\times1$ 卷积等价于「在每个像素的位置上，对通道做一次全连接」——相当于在每个像素里
   塞进了一个微型 MLP，非线性能力大大增强。
2. **彻底取消全连接层**：最后一个 NiN 块的输出通道数直接等于类别数（10），然后用一个
   **全局平均池化（GAP）** 把每个通道的整张图压成一个数，就得到 10 个 logits。
   参数量骤降，但训练往往更慢（书里明确提到了这一点）。

本练习的任务划分和 VGG 类似，核心是写好两个函数：
- 任务 1a：实现 `nin_block`（普通卷积 + 两个 1×1 卷积）
- 任务 1b：实现 `build_nin`（拼装整网，**注意最后没有 Linear**）

其余任务（数据加载、评估、训练、画图）和前两份练习完全一样——
如果你写过 AlexNet 或 VGG，任务 3~6 可以直接参考自己的实现。

---

## 准备工作

1. 确认环境有 `torch`、`torchvision`、`matplotlib`（本练习不需要其他第三方库）。
2. 运行下面一行，确认设备情况：
   ```python
   python -c "import torch; print(torch.cuda.is_available())"
   ```
   - 输出 `True`：完整训练无压力。
   - 输出 `False`：先用 `--smoke` 模式验证代码正确性，完整训练 NiN 会非常慢。
3. 通读一遍 `nin_practice.py` 的 `main()`，了解任务之间的调用关系。

---

## 任务 1：实现 NiN 块和网络（`nin_block` + `build_nin`）

### 1a. `nin_block(in_channels, out_channels, kernel_size, strides, padding)`

一个 NiN 块 = 1 个普通卷积 + ReLU + 2 个 1×1 卷积（各接 ReLU）。

要点：
- 第一个卷积是普通的 `Conv2d(in_channels, out_channels, kernel_size, strides, padding)`——
  窗口形状、步幅、填充都由参数传入，负责空间特征提取。
- 后面两个卷积是 `kernel_size=1` 的 1×1 卷积，**输入和输出通道数都是 `out_channels`**
  （通道数不再变化），它们在每个像素位置上做逐像素全连接。
- 三个卷积后面**都要**接 ReLU。

**思考题**：为什么书里用两个 1×1 卷积，而不是一个或一个都不用？
（提示：一个 1×1 卷积只是一层线性变换 + 激活；叠两个才构成真正的「两层微型 MLP」。
书 7.3 节的练习 2 让你删掉一个观察现象，可以回头做实验验证。）

### 1b. `build_nin(num_classes=10)`

按下表把 4 个 NiN 块和池化/正则层按顺序拼成一个 `nn.Sequential`：

| # | 层 | 关键参数 | 说明 |
|---|----|----------|------|
| 1 | NiN块 | 1→96 通道，kernel=11, stride=4, padding=0 | 仿 AlexNet 的大窗口 |
| 2 | MaxPool2d | kernel=3, stride=2 | |
| 3 | NiN块 | 96→256 通道，kernel=5, padding=2 | |
| 4 | MaxPool2d | kernel=3, stride=2 | |
| 5 | NiN块 | 256→384 通道，kernel=3, padding=1 | |
| 6 | MaxPool2d | kernel=3, stride=2 | |
| 7 | Dropout | p=0.5 | |
| 8 | NiN块 | 384→num_classes 通道，kernel=3, padding=1 | **输出通道 = 类别数** |
| 9 | AdaptiveAvgPool2d | output_size=(1, 1) | **全局平均池化，替代全连接层** |
| 10 | Flatten | | 变成 (批量, 10) logits |

**注意**：这里**没有** `Linear`！第 8 块的输出通道数直接是 `num_classes`，GAP 之后 Flatten 就是最终结果。
如果你发现自己在写 `nn.Linear(...)`，那一定是走回老路了。

**验收标准**：函数返回一个 `nn.Sequential`，不报错即可进入任务 2（形状检查会兜底）。

---

## 任务 2：形状自检（`check_shapes`）

构造一个形状为 `(1, 1, 224, 224)` 的随机张量，逐层前向传播并打印每层的
类名和输出形状。

**验收形状表**（对照你的打印输出）：

| 层 | 输出形状 |
|----|----------|
| 输入 | (1, 1, 224, 224) |
| 第 1 个 NiN 块 | (1, 96, 54, 54) |
| Pool1 | (1, 96, 26, 26) |
| 第 2 个 NiN 块 | (1, 256, 26, 26) |
| Pool2 | (1, 256, 12, 12) |
| 第 3 个 NiN 块 | (1, 384, 12, 12) |
| Pool3 | (1, 384, 5, 5) |
| Dropout | (1, 384, 5, 5) |
| 第 4 个 NiN 块 | (1, 10, 5, 5) |
| 全局平均池化 | (1, 10, 1, 1) |
| Flatten | (1, 10) |

提示：`nn.Sequential` 里嵌套的 NiN 块本身也是模块，逐层打印时块整体只占一行，
显示的是**整个块跑完**后的输出形状。

**思考题**：全局平均池化这一步把 `(1,10,5,5)` 变成 `(1,10,1,1)`——它到底做了什么，
为什么能替代全连接层？参数量是多少？（答案：0 个参数，纯粹对每张图求平均。）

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
- 可选加分项：仿照 d2l 的 `train_ch6`，对卷积层做 Xavier 初始化
  （`nn.init.xavier_uniform_`）。不做也能训练，但收敛可能略慢。
- NiN 没有全连接层，Xavier 初始化只需要照顾 `nn.Conv2d`。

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
python nin_practice.py
```

**预期结果**（GPU + 完整 10 epochs，lr=0.1，与书 7.3 节一致）：
- test acc 约在 **0.86~0.90**（和书中运行结果量级一致；NiN 精度略低于 VGG 的 0.90~0.92）；
- 第 1 个 epoch 结束时 test acc 通常已经到 0.7~0.8，之后缓慢爬升；
- loss 从 ~1.0 快速降到 ~0.3。
- **训练时间通常比 AlexNet / VGG 更长**——这是 NiN 用 GAP 替代全连接层的代价，属正常现象。

如果 test acc 明显低于 0.8：检查 `nin_block` 里 1×1 卷积的通道数是否为 `out_channels`、
最后一块的输出通道是否等于类别数、GAP 有没有写对、学习率是否被改动。

---

## 进阶挑战（选做，对应书上练习）

1. **参数量对比**（书 7.3 练习 3）：打印 `sum(p.numel() for p in net.parameters())`，
   对比 NiN、VGG（你之前的 solution）、AlexNet 的参数量。NiN 应该少一个数量级左右——
   体会「去掉全连接层」带来的参数骤降。
2. **删掉一个 1×1 卷积**（书 7.3 练习 2）：把 `nin_block` 里的两个 1×1 卷积改成只留一个，
   重新训练，观察精度变化。这验证了「两层微型 MLP 比一层表达力强」。
3. **调整超参数**（书 7.3 练习 1）：试试 lr=0.05 / 0.2，或把 epoch 提到 20，
   看 test acc 还能不能涨；train/test 曲线有没有分叉（过拟合迹象）。
4. **思考题**（书 7.3 练习 4）：如果不用 NiN 块，直接把第 3 块的 `384×5×5` 表示
   用一个 `Conv2d(384, 10, kernel_size=5)` 压成 `10×1×1`，会有什么问题？
   （提示：对比一下参数量和中间非线性层数。）
5. **GAP vs Flatten+Linear**：在最后手动加一个 `Flatten + Linear(10, 10)` 替代 GAP，
   对比参数量和精度，理解 NiN 的设计取舍。

---

## 常见坑（只提醒现象，不解法）

- 最后一层输出不是 `(1,10)` → 检查第 4 个 NiN 块的输出通道是不是 `num_classes`、
  GAP 的 output_size 是不是 `(1,1)`、有没有误加 `Flatten` 之外的层。
- 形状检查时第 1 个 NiN 块后不是 54×54 → 检查首层卷积的 stride=4、padding=0
  有没有写反或漏写。
- 1×1 卷积报通道数不匹配 → 它的输入/输出通道都应等于该块的 `out_channels`，
  不要写成 `in_channels`。
- 三个卷积漏了 ReLU → 每个卷积后面都要跟一个 ReLU，一共三个。
- Windows 下 DataLoader 卡死或多进程报错 → 确认代码有 `if __name__ == "__main__"`
  保护（骨架已有），或把 `num_workers` 设为 0。
- 训练时 test acc 忽高忽低且 train acc 极高 → 想想哪些层只在训练时生效，
  评估时忘了什么（Dropout 评估时要关）。
- 训练异常慢 → NiN 本来就更慢；如果慢到无法接受，先用 `--smoke` 验证代码，
  再考虑减小 batch_size 或用更小的输入尺寸（记得重算形状表）。
