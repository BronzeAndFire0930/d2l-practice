# 7.1 深度卷积神经网络（AlexNet）练习指引

> 目标：不使用 d2l 库，只用 PyTorch 官方 API（torch / torchvision）+ matplotlib，
> 从零搭建并训练 AlexNet，在 Fashion-MNIST 上完成分类任务。
>
> 配套文件：
> - `alexnet_practice.py` —— 你要填的骨架代码（所有 TODO 都是你的练习题）
> - `solution.py` —— 参考答案（**强烈建议全部写完再对照**）
>
> 运行方式：
> ```bash
> python alexnet_practice.py            # 完整训练（GPU 约 10-20 分钟）
> python alexnet_practice.py --smoke    # 快速验证模式（1 epoch，少量 batch，CPU 也能跑）
> ```

---

## 准备工作

1. 确认环境有 `torch`、`torchvision`、`matplotlib`（本练习不需要其他第三方库）。
2. 运行下面一行，确认设备情况：
   ```python
   python -c "import torch; print(torch.cuda.is_available())"
   ```
   - 输出 `True`：完整训练无压力。
   - 输出 `False`：先用 `--smoke` 模式验证代码正确性，完整训练会非常慢（可能数小时）。
3. 通读一遍 `alexnet_practice.py` 的 `main()`，了解任务之间的调用关系。

---

## 任务 1：搭建 AlexNet（`build_alexnet`）

把下面的「结构表」翻译成 `nn.Sequential`。这就是 AlexNet（书 7.1 节的精简版，
去掉了原论文的双 GPU 数据流设计），输入为 224×224 的单通道图像。

| # | 层 | 关键参数 | 说明 |
|---|----|----------|------|
| 1 | Conv2d | kernel=11, stride=4, padding=1，输出通道 96 | 大窗口捕捉大图目标 |
| 2 | MaxPool2d | kernel=3, stride=2 | |
| 3 | Conv2d | kernel=5, padding=2，输出通道 256 | 填充使高宽不变 |
| 4 | MaxPool2d | kernel=3, stride=2 | |
| 5 | Conv2d | kernel=3, padding=1，输出通道 384 | |
| 6 | Conv2d | kernel=3, padding=1，输出通道 384 | |
| 7 | Conv2d | kernel=3, padding=1，输出通道 256 | |
| 8 | MaxPool2d | kernel=3, stride=2 | |
| 9 | Flatten | | 卷积块 → 向量 |
| 10 | Linear | 6400 → 4096 | 后接 ReLU + Dropout(0.5) |
| 11 | Linear | 4096 → 4096 | 后接 ReLU + Dropout(0.5) |
| 12 | Linear | 4096 → 10 | 输出层，Fashion-MNIST 只有 10 类 |

**注意：每个卷积层之后都要跟 ReLU**（表里没重复写）。全连接的 ReLU 与 Dropout
是独立的层，需要按顺序加进 Sequential。

**验收标准**：函数返回一个 `nn.Sequential`，不报错即可进入任务 2（形状检查会兜底）。

---

## 任务 2：形状自检（`check_shapes`）

构造一个形状为 `(1, 1, 224, 224)` 的随机张量，逐层前向传播并打印每层的
类名和输出形状——这是检查网络搭没搭对最快的方法。

**验收形状表**（对照你的打印输出）：

| 层 | 输出形状 |
|----|----------|
| 输入 | (1, 1, 224, 224) |
| Conv1 | (1, 96, 54, 54) |
| Pool1 | (1, 96, 26, 26) |
| Conv2 | (1, 256, 26, 26) |
| Pool2 | (1, 256, 12, 12) |
| Conv3 / Conv4 / Conv5 | (1, 384, 12, 12) → (1, 384, 12, 12) → (1, 256, 12, 12) |
| Pool3 | (1, 256, 5, 5) |
| Flatten | (1, 6400) |
| FC1 / FC2 | (1, 4096) |
| 输出层 | (1, 10) |

**思考题**：5×5×256 为什么正好等于 6400？如果第一层卷积的 padding 从 1 改成 0，
后面哪一层会第一个报错？（改完记得改回来）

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
（通常 3 个 batch 就能到 0.5 左右——这证明训练在起作用）。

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
python alexnet_practice.py
```

**预期结果**（GPU + 完整 10 epochs）：
- test acc 约在 **0.85 上下**（和书中运行结果一致）；
- 第 1 个 epoch 结束时 test acc 就应该到 0.8 左右，之后缓慢爬升；
- loss 从 ~0.7 快速降到 ~0.2。

如果 test acc 明显低于 0.8：检查结构表有没有抄错层参数、学习率是否被改动。

---

## 进阶挑战（选做，对应书上练习）

1. 把 `num_epochs` 提到 20，观察 test acc 还能涨多少？开始过拟合了吗？
2. AlexNet 对 Fashion-MNIST 来说太重了。试着砍掉一层卷积或缩小全连接层，
   用更少的时间达到接近的精度。
3. 设计一个直接在 28×28 输入上工作的 AlexNet 变体（提示：第一层窗口、步幅，
   以及最后的 Linear 输入维度都要重算）。
4. 把 batch_size 从 128 改成 32 / 256，观察训练速度和最终精度的变化。
5. 把 Dropout + ReLU 搬进 LeNet-5（6.6 节），看精度有没有提升。

---

## 常见坑（只提醒现象，不解法）

- 第一层卷积输出形状和验收表对不上 → 检查 stride / padding 参数顺序。
- Flatten 之后报矩阵维度错误 → 最后一次池化输出的高×宽×通道数 ≠ 6400，
  回任务 2 对照形状表找哪里丢了尺寸。
- Windows 下 DataLoader 卡死或多进程报错 → 确认代码有 `if __name__ == "__main__"`
  保护（骨架已有），或把 `num_workers` 设为 0。
- 训练时 test acc 忽高忽低且 train acc 极高 → 想想哪些层只在训练时生效，
  评估时忘了什么。
- GPU 显存不足（OOM）→ 减小 batch_size。
