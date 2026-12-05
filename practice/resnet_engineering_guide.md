# 7.6 残差网络：工程实践练习指南

> 目标：残差块自己手写（吃透结构），训练流程按真实项目标准搭一遍。
> 数据集换成 **CIFAR-10 / CIFAR-100**（3 通道 32×32，更接近真实图像任务）。
>
> 依赖只有 `torch` / `torchvision` / `matplotlib`（加 Python 标准库 `logging`、`argparse`、`json`）。不依赖 d2l。
>
> 本地只写码，训练在服务器跑：
> `本地 py_compile 语法检查 → 传服务器 → --smoke 验证 → 完整训练`。

---

## 0. 这次和之前练习的区别

| 维度 | 之前（AlexNet ~ GoogLeNet） | 这次（工程实践） |
|------|------------------------------|------------------|
| 目标 | 复现 d2l 结构，跑通就行 | 可复现、可断点、可对比、可部署 |
| 数据 | Fashion-MNIST，单通道，无增强 | CIFAR-10/100，三通道，完整增强管线 |
| 训练循环 | 固定 lr，手写 for 循环 | AMP + OneCycleLR + label smoothing + 早停 |
| 状态管理 | 无 | checkpoint 断点续训（含优化器 / 调度器 / scaler / rng） |
| 可观测性 | 打印 + 曲线 | 结构化日志 + 曲线 + 混淆矩阵 + 每类准确率 |
| 模型交付 | 只有一个 .py | TorchScript 导出 + 单张推理 + 延迟测量 |

残差块仍要自己写——这是这一章的知识核心，不能省。

---

## 1. 工程约定（先定规矩）

### 1.1 每次运行一个独立实验目录

```
runs/
└── resnet18_cifar10_001/
    ├── config.json          # 本次全部超参，序列化保存
    ├── train.log            # 结构化日志
    ├── best.pt              # val acc 最高的 checkpoint
    ├── last.pt              # 最后一个 epoch 的 checkpoint（用于续训）
    ├── curve.png            # loss / acc 曲线
    └── confusion.png        # 混淆矩阵
```

**为什么重要**：没有 config 快照的实验无法复现；没有 last.pt 的实验中断一次就得从头跑。这两条是工程和玩具的分界线。

### 1.2 所有超参走 argparse，不写死在代码里

至少暴露：`--dataset cifar10|cifar100`、`--arch resnet18|resnet34`、`--epochs`、`--batch-size`、`--lr`、`--wd`、`--label-smoothing`、`--amp`、`--resume`、`--smoke`、`--seed`、`--out-dir`。

启动时把 `vars(args)` 存成 `config.json`，之后所有结果都对应这份配置。

### 1.3 固定随机性

```python
def set_seed(seed: int):
    import random, numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)          # 若装了 numpy；torchvision 依赖它
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True    # 输入尺寸固定，开 benchmark 加速
    # 要完全可复现则改用下面两行（会慢）：
    # torch.backends.cudnn.benchmark = False
    # torch.backends.cudnn.deterministic = True
```

注意 `benchmark=True` 和 `deterministic=True` 是取舍关系，不是都要开。CIFAR 尺寸固定，开 benchmark 更实用。

---

## 2. 数据管线（CIFAR-10 / CIFAR-100）

### 2.1 关键事实

- 32×32 × 3 通道，训练集 50,000 张，测试集 10,000 张；
- CIFAR-10 有 10 类，CIFAR-100 有 100 类（20 个超类）；
- **必须用 CIFAR 自己的归一化统计量**，用 ImageNet 的 mean/std 会掉点。

```python
STATS = {
    "cifar10":  ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
}
```

### 2.2 训练 / 测试 transform 必须不同

```python
def build_transforms(name):
    mean, std = STATS[name]
    train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),      # 随机裁剪 + 反射填充
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test = transforms.Compose([
        transforms.ToTensor(),                     # 测试集绝不能随机增强
        transforms.Normalize(mean, std),
    ])
    return train, test
```

**思考题**：`RandomCrop(32, padding=4)` 为什么能提升泛化？它和 `Resize` 有何本质区别？（提示：它不破坏物体的局部纹理统计，相当于告诉网络"猫在画面左上角也是猫"。）

### 2.3 DataLoader 性能参数

```python
loader = DataLoader(
    dataset, batch_size=128, shuffle=(train_set is not None),
    num_workers=4, pin_memory=True, persistent_workers=True,
    drop_last=True,          # 训练时丢掉不足一个 batch 的尾巴，BN 统计更稳
)
```

- `pin_memory=True` + `.to(device, non_blocking=True)` 是标配；
- `persistent_workers=True` 避免每个 epoch 重启 worker；
- Windows 本地调试时 `num_workers=0`（spawn 开销大），服务器 Linux 用 4~8。

**验收**：取一个 batch，`X.shape == (128, 3, 32, 32)`，`y.dtype == torch.int64`。

---

## 3. 手写残差结构（练习主体）

### 3.1 CIFAR 变体与 d2l 版本的两处关键不同

1. **stem 不同**：d2l 的 7×7 s2 + MaxPool 是为 224×224 设计的；CIFAR 只有 32×32，照搬会把空间压到 8×8 再也没得降。工程上改成 `3×3, s=1, padding=1`，**不加 MaxPool**，进第一个 stage 时仍是 32×32。
2. **投影 shortcut 带 BN**：d2l 的 1×1 投影只有一个 Conv；工程实现（torchvision 风格）是 `Conv1×1 + BN`，否则相加前两路分布不对齐。

### 3.2 BasicBlock 骨架（任务 1）

```python
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        # TODO: 当 stride != 1 或 in_ch != out_ch * expansion 时，
        #       用 1×1 卷积 + BN 把 shortcut 投影到相同形状；
        #       否则 shortcut = nn.Identity()
        self.shortcut = ...

    def forward(self, x):
        identity = self.shortcut(x)
        # TODO: conv1 -> bn1 -> relu -> conv2 -> bn2
        # TODO: 相加后再 relu（注意：相加在 BN 之后、ReLU 之前）
        return ...
```

**易错点**：
- Conv 用 `bias=False`（后面有 BN，bias 是冗余参数）；
- 相加的张量必须 `(N, C, H, W)` 完全一致，`stride=2` 那一步是主要错误来源；
- 残差分支最后**不加 ReLU**，相加之后才加（这是 PreActivation 与原始 ResNet v1 的差别，这里用 v1）。

### 3.3 ResNet 组装（任务 2）

```python
def make_stage(block, in_ch, out_ch, num_blocks, stride):
    # TODO: 第一个 block 用传入的 stride（下采样），其余用 stride=1
    #       返回 nn.Sequential(*blocks)
```

四个 stage 的配置（ResNet-18：`[2, 2, 2, 2]`；ResNet-34：`[3, 4, 6, 3]`）：

| 模块 | 结构 | 输出形状（输入 1×3×32×32） |
|------|------|----------------------------|
| stem | Conv3×3 s1 p1 + BN + ReLU | (1, 64, 32, 32) |
| layer1 | 2× BasicBlock(64→64), s=1 | (1, 64, 32, 32) |
| layer2 | 2× BasicBlock(64→128), 首个 s=2 | (1, 128, 16, 16) |
| layer3 | 2× BasicBlock(128→256), 首个 s=2 | (1, 256, 8, 8) |
| layer4 | 2× BasicBlock(256→512), 首个 s=2 | (1, 512, 4, 4) |
| head | AdaptiveAvgPool2d(1) + Flatten + Linear(512, num_classes) | (1, 10) 或 (1, 100) |

**验收**：写一个 `check_shapes()`，用 `torch.randn(1,3,32,32)` 逐模块打印形状，对照上表；再打印 `sum(p.numel() for p in net.parameters())`，ResNet-18 应约 **11.2M**。

### 3.4 初始化（任务 3）

```python
def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)
```

`mode="fan_out"` 是残差网络的关键：它让前向传播时方差稳定，配合 BN 才能训练深网。

---

## 4. 训练配置（工程核心）

### 4.1 损失与优化器

```python
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)   # CIFAR-100 尤其有效
optimizer = torch.optim.SGD(
    [p for p in net.parameters() if p.requires_grad],
    lr=0.1, momentum=0.9, weight_decay=5e-4,
    nesterov=True,
)
```

`label_smoothing=0.1` 把 one-hot 的 1 分给其他类 0.1/10，抑制过置信，CIFAR-100 上通常有 1~2 个点收益。

**进阶**：BN 的 weight/bias 不做 weight decay（只对 conv/linear 的 weight decay），这是常见工程细节，可以作为加分项自己实现参数分组。

### 4.2 学习率调度：OneCycleLR（高频坑在这里）

```python
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=0.1, epochs=100,
    steps_per_epoch=len(train_loader),
    pct_start=0.1, div_factor=25, final_div_factor=1000,
)
```

**`OneCycleLR` 必须每个 batch 调用 `scheduler.step()`，不是每个 epoch**。把位置写错是最常见的"为什么 lr 一直是 0.1"的原因。若用 `CosineAnnealingLR` 才是每 epoch 一次。

### 4.3 AMP 混合精度（任务 4）

```python
scaler = torch.amp.GradScaler("cuda", enabled=args.amp)   # 旧版 torch.cuda.amp.GradScaler()

# 训练循环内部顺序，三步不能乱：
with torch.amp.autocast("cuda", enabled=args.amp):
    logits = net(x)
    loss = criterion(logits, y)

scaler.scale(loss).backward()
scaler.step(optimizer)          # 内部会先 unscale 再检查 inf/NaN，跳过坏梯度
scaler.update()
optimizer.zero_grad(set_to_none=True)
scheduler.step()                # OneCycleLR：每个 batch
```

顺序口诀：**scale → backward → step → update → zero_grad → scheduler.step**。`scaler.update()` 必须在 `scaler.step()` 之后。

AMP 通常带来 1.5~2× 加速、显存减半，精度基本不掉。

### 4.4 梯度裁剪（可选）

在 `scaler.unscale_(optimizer)` 之后、`scaler.step()` 之前调用 `torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=5.0)`。顺序错了 AMP 会报错。

---

## 5. 训练循环与状态管理（任务 5）

### 5.1 一个 epoch 的结构

```python
def train_one_epoch(net, loader, criterion, optimizer, scheduler, scaler, device):
    net.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        # ... AMP 训练步骤（见 4.3）
        bs = y.size(0)
        total_loss += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        total += bs
    return total_loss / total, correct / total
```

注意用 `.item()` 记录 loss 会同步 GPU，如果你想榨干性能，可以累积 tensor 到 epoch 末再 `.item()` 一次。先跑通，再优化。

### 5.2 Checkpoint 必须存全状态

```python
def save_ckpt(path, net, optimizer, scheduler, scaler, epoch, best_acc, args):
    torch.save({
        "model": net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_acc": best_acc,
        "config": vars(args),
        "rng_state": torch.get_rng_state(),
    }, path)
```

**只存 `model.state_dict()` 无法续训**——这是最常见的工程缺陷。恢复时按同样的 key 逐个 `load_state_dict`，并 `torch.set_rng_state(ckpt["rng_state"])` 恢复随机性，否则数据增强的随机序列断了，续训前后的采样分布不一致。

### 5.3 早停

维护 `best_acc` 和 `no_improve` 计数，连续 `patience=15` 个 epoch 没提升就停。每次刷新 best 时存 `best.pt`。每 epoch 结束都存 `last.pt`。

### 5.4 日志

用 `logging` 同时输出到控制台和 `train.log`，每条记录带 epoch、lr、train/val loss/acc、耗时。格式示例：

```
[epoch 023/100] lr=0.04217 train_loss=0.8123 train_acc=0.9234 val_loss=0.9012 val_acc=0.8876 38.2s
```

结构化日志的价值在于：训练完能直接 grep 出某一轮的状态，而不是对着控制台翻屏。

---

## 6. 评估与可视化（任务 6）

### 6.1 评估函数

```python
@torch.no_grad()
def evaluate(net, loader, criterion, device, tta=False):
    net.eval()                       # 必须！BN 要用 running 统计
    ...
    if tta:                          # 测试时增强：水平翻转平均
        logits = (net(x) + net(torch.flip(x, dims=[3]))) / 2
```

CIFAR-100 可以额外算 top-5：`logits.topk(5, dim=1).indices.eq(y.unsqueeze(1)).any(1)`。

### 6.2 混淆矩阵（不引入 sklearn，自己算）

```python
def confusion_matrix(net, loader, num_classes, device):
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    net.eval()
    with torch.no_grad():
        for x, y in loader:
            pred = net(x.to(device)).argmax(1).cpu()
            for t, p in zip(y, pred):
                cm[t, p] += 1
    return cm
```

用 `matplotlib` 的 `imshow` 画热力图（对角线亮说明分类好），并打印每类准确率、找出最差的 5 类——这是定位数据或标注问题最直接的手段。

### 6.3 曲线

一张图两个子图：左 loss（train/val），右 acc（train/val）。保存 `curve.png`。看曲线要能回答：过拟合从第几轮开始？lr 调度是否生效？AMP 是否让 loss 出现异常 spike？

---

## 7. 导出与推理（任务 7，工程收尾）

```python
# 1) 从 best.pt 恢复模型
net.load_state_dict(torch.load("runs/.../best.pt", map_location="cpu")["model"])
net.eval()

# 2) 导出 TorchScript（残差块有 if 分支，用 script 而不是 trace）
scripted = torch.jit.script(net)
scripted.save("resnet18_cifar10.pt")

# 3) 单张推理
@torch.no_grad()
def predict(model, image_tensor, classes):
    logits = model(image_tensor.unsqueeze(0).to("cuda"))
    prob = logits.softmax(1).squeeze(0)
    top = prob.topk(3)
    return [(classes[i], float(p)) for i, p in zip(top.indices, top.values)]
```

延迟测量：先 warmup 20 次，再跑 100 次取平均，报告 ms/image 和 images/s。对比 FP32 与 AMP 的推理速度，这就是 AMP 收益的实证。

---

## 8. 实验清单（按顺序做，每项都有验收点）

| # | 任务 | 验收标准 |
|---|------|----------|
| 0 | 环境 + 服务器下载 CIFAR 数据集 | `CIFAR10(root=..., download=True)` 成功 |
| 1 | `BasicBlock` + `make_stage` + `build_resnet` | 形状表全对，参数量 ~11.2M |
| 2 | 数据管线 + 增强 | batch shape 正确，随机裁剪生效 |
| 3 | 初始化 + loss + optimizer + OneCycleLR | 打印 lr 确认每个 batch 在变 |
| 4 | AMP 训练循环 + checkpoint + 续训 | 中断后能恢复，loss 从断点继续降 |
| 5 | 早停 + 日志 + 曲线 + 混淆矩阵 | 生成全部实验产物 |
| 6 | TTA + 导出 + 单张推理 + 延迟测量 | 导出的模型独立运行正确 |

**Smoke 模式**：`--smoke` 时把 epochs=1、每 epoch 只跑 20 个 batch、数据集用 `Subset` 取前 512 张，目的是 30 秒内验证管线全通。

---

## 9. 预期结果（参考基准）

| 配置 | CIFAR-10 top-1 | CIFAR-100 top-1 |
|------|----------------|-----------------|
| ResNet-18，基础增强，100 epochs | 93~95% | 74~78% |
| + label smoothing + AMP + TTA | 94~96% | 76~80% |

单卡 3090 上 ResNet-18 跑 CIFAR-10 100 epochs 约 20~40 分钟（AMP 开启）。

**消融实验建议**（每个技巧值多少，用数据说话）：

1. 关掉 RandomCrop/Flip → 看泛化掉多少（这是增强的价值）；
2. 关掉 OneCycleLR，用固定 lr → 看收敛速度和终点差多少；
3. 关掉 AMP → 对比速度和显存（精度应基本不变）；
4. 关掉 label smoothing（CIFAR-100）→ 看 overconfidence 和 acc；
5. 和 `torchvision.models.resnet18(weights=IMAGENET1K_V1)` 微调对比 → 看预训练迁移相对从头训练的优势（呼应工程里"什么时候该用预训练"的决策）。

---

## 10. 常见坑（只说现象和定位方向）

- **loss 变成 NaN** → AMP 下梯度溢出；检查 scaler 顺序，用 `scaler.scale(loss).backward()` 不能漏。
- **lr 一直是 0.1 不变** → OneCycleLR 的 `step()` 放错到 epoch 循环外了。
- **续训后 acc 暴跌** → 没恢复 rng_state / optimizer / scheduler 状态，或 `best_acc` 被重置。
- **训练 acc 高、val acc 低** → 增强不够或过拟合；先加 RandomCrop，再试 label smoothing。
- **CIFAR-100 acc 停在 30% 左右** → 检查输出层是不是忘了改成 100 类。
- **val acc 波动大** → batch size 太小导致 BN 统计不稳；`drop_last=True`，或加大 batch。
- **Windows 本地 DataLoader 卡死** → `num_workers=0`。
- **导出后推理结果和训练时不一致** → 忘了 `net.eval()`，BN 还在用 batch 统计。
- **torchvision 版本 API 差异** → `torch.amp.autocast("cuda")` 需 torch≥2.3；老版本用 `torch.cuda.amp.autocast()`。

---

## 11. 进阶挑战（选做）

1. **Bottleneck + ResNet-50**：实现 `expansion=4` 的 1×1→3×3→1×1 块，参数量约 23.5M，对比 CIFAR 上是否值得。
2. **MixUp / CutMix**：数据增强进阶，CIFAR-100 上常有 2~3 个点收益。
3. **EMA（指数移动平均）**：维护一份权重影子 `ema = decay*ema + (1-decay)*model`，评估用 EMA 权重，通常更稳。
4. **学习率查找器**：lr 从 1e-5 指数增到 1，画 loss-lr 曲线，找 loss 开始上升前的最大 lr。
5. **DDP 多卡**：用 `torchrun --nproc_per_node=2` 起分布式训练，对比吞吐。
6. **PreAct ResNet**：把 BN/ReLU 移到卷积之前（identity 映射更干净），阅读并复现，回答"为什么 PreAct 更容易训练超深网络"。
