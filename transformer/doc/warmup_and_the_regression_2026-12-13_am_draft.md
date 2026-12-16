---
template: doc
title: 为什么后来的实验越做越差
subtitle: 一次 warmup 丢失的复盘（exp001 ~ exp011）
file: warmup-and-the-regression
lang: zh
date: 2026-12-13
---

不是 conv 的锅，不是 flash 的锅，是学习率调度里悄悄丢掉了 warmup。

## 0. 先说结论

| 指标 | 之前最好 | 中途最差 | 现在最好 |
|---|---|---|---|
| best test_acc | 0.7093（exp001） | 0.6665（exp009） | **0.7278（exp011）** |

中途所有实验都比最早的差。原因不是架构改坏了，而是**重写训练脚本时把 warmup 弄丢了**：proto 里 `warmup_steps` 字段一直存在，但新代码从来没读它。把 warmup 加回去（exp011），精度立刻从 0.6665 跳回 0.7278，训练集准确率从 0.738 回到 0.855——比历史最好的 exp001 还高 1.85 个百分点。

```callout ok 一句话
问题不在模型，在优化：少了 warmup，AdamW 从第一步就用满步幅，把模型推进了坏盆地。
```

## 1. 故事从哪开始

最早的 exp001 和 exp002 表现不错：

- exp001：patch 4（64 个 token）、d_model=384，test_acc **0.7093**
- exp002：patch 2（256 个 token）、d_model=256，test_acc **0.7026**

之后为了做各种对照，模型和训练脚本都改了不少。结果新实验全部掉到 **0.67 ~ 0.69**。看起来像「越改越糟」。

但这些数字本身不算灾难，训练看起来也很正常——loss 正常下降，曲线正常收敛，没有 NaN，没有发散。**问题藏在一个不显眼的地方：模型连训练集都学不好了。**

## 2. 第一个线索：训练集准确率

只看 test_acc 会误判。把 train_acc 摆出来，问题就清楚了：

| 实验 | 配方 | train_acc@40 | best test |
|---|---|---|---|
| exp001 | 老配方（有 warmup） | **0.8499** | 0.7093 |
| exp002 | 老配方（有 warmup） | 0.7873 | 0.7026 |
| exp005 | 新配方（无 warmup） | 0.7580 | 0.6888 |
| exp009 | 新配方（无 warmup） | 0.7379 | 0.6665 |

```chart bar unit=%
       | train_acc@40
exp001 | 84.99
exp002 | 78.73
exp005 | 75.80
*exp009 | 73.79
```

如果是**过拟合**，train_acc 会很高而 test 低。现在是 train_acc 本身从 0.85 掉到 0.74。**模型在训练集上都没学透**，说明是优化出了问题，不是容量不够、也不是正则太强。

这一步很关键：它把排查方向从「模型结构」转向了「训练过程」。

## 3. 逐个排除：不是它们的锅

排查的基本功是**一次只改一个变量**。以下每一项都有干净对照，可以直接排除。

### 3.1 conv stem 不是问题

有段时间怀疑「把 patch 切分从 Linear 换成 Conv2d 导致的」。直接验证：非重叠的 `Conv2d(3→D, k=4, s=4)` 和「先切 patch 再 `Linear(48→D)`」在**同一组权重下输出差 7×10⁻⁷**——两者是同一个数学函数，只是权重张量的排列方式不同。

而且 exp002 用的就是 conv stem，train_acc 0.787，离 exp001 不远。conv 无辜。

### 3.2 flash attention 不是问题

exp005（flash）和 exp006（naive 显式矩阵）是唯一只差 attention 实现的一对：

- exp005：0.6888
- exp006：0.6845

差 0.43 个百分点，而 10k 测试集的标准误就有 0.46 个百分点——**0.93σ，完全在噪声内**。flash 只赢速度和显存（2.1× 快、显存省 1.8 GB），精度一模一样。

### 3.3 d_model 不是问题

exp005（d=256）vs exp008（d=384）：0.6888 vs 0.6874，差 0.54σ。参数翻 2.25 倍、时间翻 2.2 倍，精度纹丝不动。加宽没用，说明瓶颈不在容量。

### 3.4 bf16 softmax 不是问题

为了让 softmax 也跑 bf16，对比过强制 bf16 和 fp32 两条路径。在真实训练路径上（attention 后面跟 bf16 matmul），两者概率矩阵**8 层全部逐位相同**。fp32 softmax 的结果最后也要降到 bf16 才能进下一个矩阵乘，所以在这个管线里 bf16 softmax 是无损的。

### 3.5 gradient checkpointing 不是问题

`torch.utils.checkpoint(use_reentrant=False)` 只是把前向重算一遍来省显存，数学上精确等价，不会改变结果。

## 4. 真凶：warmup 不见了

排除法之后，剩下两处变化是重写训练脚本时**同时引入**的：

1. 给 attention 加了 `out_proj`（输出投影）
2. **丢掉了 warmup**

第 2 条很快就坐实了：`proto` 里明明有 `warmup_steps` 字段，注释写着「学习率 warmup 步数」，但新的 `train.py` 里**一处都没有引用它**。老脚本的 warmup 是 300 步，新脚本从第一个 batch 开始就是满学习率 3e-4。

```flow TB
Start -> Full lr from step 0: no warmup
Full lr from step 0 -> Noisy v, full-size steps
Noisy v, full-size steps -> Bad basin
Bad basin -> Low train acc
Start -> Linear warmup 300 steps: warmup
Linear warmup 300 steps -> Stable v estimate
Stable v estimate -> Good basin
Good basin -> High train acc
```

小细节能佐证：exp009 在**第 1 个 epoch 测试精度 0.3210，所有实验里最高**。但最终 train_acc 最低，只有 0.738。**「起步最快、终点最低」**，这是「早期步子太大、冲进了坏地方」的典型形状。

## 5. warmup 到底在防什么

### 5.1 AdamW 的每一步都有固定「步幅」

AdamW 的更新大致是：

$$\theta \leftarrow \theta - \eta \cdot \frac{m}{\sqrt{v} + \epsilon}$$

关键在 $m / \sqrt{v}$ 这个归一化。它把各方向更新压到差不多 ±1 量级，**和梯度本身大小关系不大**。所以每一步的权重移动幅度约等于学习率 η，而不是「梯度小就走得少」。

### 5.2 训练最初几步有两个麻烦

**麻烦一：`v` 是坏估计。** 第 1 步时 `v` 只由单个 batch 的梯度算出来，噪声极大。某些方向的梯度这一步恰好很小，`√v` 就小，该方向的更新会被放大到满步幅——方向由噪声决定。

**麻烦二：初始化的尺度是精心设计的。** 权重初始化标准差 0.02、LayerNorm 的权重初始化为 1、attention logits 初始接近 0（softmax 接近均匀分布）。如果第一步就给每个权重 3e-4 的位移，相当于在尚未站稳的状态下猛推一把。多层叠加后，attention 可能过早进入「饱和」（几乎 one-hot）或「塌缩」（几乎均匀）的配置，然后**卡在坏的位置爬不出来**。

warmup 的做法很简单：前 300 步把学习率从 1e-6 线性升到 3e-4。让 `v` 积累到可靠估计，让模型先在小步长下站稳，再放开跑。

### 5.3 为什么「先慢」反而「后快」

warmup 期间学得慢，是**故意的投资**。exp011 的前两个 epoch 落后 exp009（epoch 1：0.2523 vs 0.3210），但从 epoch 6 开始反超，之后全程领先 6~7 个百分点。最终：

| epoch | exp009 无 warmup | exp011 有 warmup | 差 |
|---|---|---|---|
| 1 | 0.3210 | 0.2523 | −6.9 pt（warmup 期学得慢） |
| 6 | 0.4863 | 0.5418 | +5.6 pt |
| 11 | 0.5507 | 0.6186 | +6.8 pt |
| 21 | 0.6157 | 0.6863 | +7.1 pt |
| 40 | 0.6653 | 0.7267 | +6.1 pt |
| **train_acc@40** | 0.7379 | **0.8546** | +11.7 pt |

```chart line unit=%
       | exp009 no warmup | exp011 warmup
1      | 32.10 | 25.23
6      | 48.63 | 54.18
11     | 55.07 | 61.86
21     | 61.57 | 68.63
40     | 66.53 | 72.67
```

## 6. 余弦退火在做什么

学习率随训练进程平滑下降：

$$lr(t) = lr_{min} + (lr_{max} - lr_{min}) \cdot \frac{1 + \cos(\pi t / T)}{2}$$

一句话：**前期大步探索，后期小步精修。**

- **前期**：离最优解远、梯度信噪比高，大步长走得快
- **后期**：接近极小值时梯度噪声占比变大，小步长相当于在谷底附近做精细搜索；大步长只会在谷底来回跳
- **余弦形状**：两端导数为零，过渡平滑，中段保持高学习率的时间比线性衰减更长

`eta_min = 1e-6`（峰值的 1/300）意味着最后一段几乎是「冻结」状态，做最后的抛光。

顺带一提：warm restart（周期性重启）在这个 40 epoch 的预算下没有收益。exp004/exp010 都试过，中段因为重启反复「遗忘」而落后 plain cosine 最多 7 个点，最终打平。它适合 100 epoch 以上的长训练。

## 7. 现在的最终配方

```text
模型：   Conv2d(3→384, k=4, s=4) 切成 64 个 token（patch 4）
         d_model=384, n_head=8, n_layer=8, FFN 4×
         flash attention（SDPA）+ out_proj
         LayerNorm + ReLU + sinusoidal 位置编码
训练：   AdamW, lr=3e-4, weight_decay=0.05
         warmup 300 步 → cosine 衰减到 1e-6
         batch 256, 40 epoch, bf16 autocast, torch.compile
         gradient checkpointing（显存 1.2 GB）
结果：   test_acc 0.7278，训练 7.3 分钟，GPU 利用率 99%
```

所有配置都在 `cfg/` 下，一行命令复现：

```bash
python train.py --model-config cfg/exp011-model.json \
                --train-config cfg/exp011-train.json
```

## 8. 附录：全部实验一览

| 实验 | 主要差异 | best test_acc | train_acc@40 | 用时 |
|---|---|---|---|---|
| exp001 | patch4 线性 stem，d384，64 token，无 out_proj，**warmup 300** | **0.7093** | 0.8499 | 8.3 min |
| exp002 | conv2x2，d256，256 token，无 out_proj，**warmup 300** | 0.7026 | 0.7873 | 29.9 min |
| exp003 | 中断（无 out_proj） | — | — | — |
| exp004 | +out_proj，warm restart（t_mult 配置错误） | 0.6920 | 0.7396 | 16.2 min |
| exp005 | +out_proj，flash，ckpt，plain cosine，**无 warmup** | 0.6888 | 0.7580 | 15.8 min |
| exp006 | 同 exp005，naive attention | 0.6845 | 0.7575 | 33.6 min |
| exp007 | 中断（bf16 softmax 试验） | — | — | — |
| exp008 | conv d384，256 token，无 warmup | 0.6874 | 0.7624 | 34.9 min |
| exp009 | conv d384，64 token（patch4），无 warmup | 0.6665 | 0.7379 | 7.4 min |
| exp010 | 同 exp009，warm restart（t_mult=1） | 0.6873 | 0.7443 | 7.4 min |
| **exp011** | **同 exp009 + warmup 300** | **0.7278** | **0.8546** | 7.3 min |

### 已排除的因素（都有干净对照）

| 怀疑对象 | 对照方式 | 结论 |
|---|---|---|
| conv stem | 数学等价证明，同权重输出差 7×10⁻⁷ | 排除 |
| flash vs naive | exp005 vs exp006，0.93σ | 精度等价，只赢速度/显存 |
| d_model 256→384 | exp005 vs exp008，0.54σ | 无收益 |
| bf16 softmax | 训练路径下与 fp32 逐位相同 | 无损 |
| gradient checkpointing | 数学精确等价 | 无损 |
| warm restart | exp004/exp010 | 40 epoch 下无收益 |
| **warmup 丢失** | **exp009 vs exp011** | **主因，+6.1 pt** |

### 判断方法小结（下次可以复用）

1. **先看 train_acc，不只看 test_acc**：train 低说明优化问题，train 高 test 低才是过拟合
2. **找「指纹」**：起步最快 + 终点最低 = 早期步长过大
3. **逐项排除**：每次只改一个变量，用统计噪声（10k 测试集约 ±0.46 pt）判断差异是否真实
4. **检查配置字段是否真的生效**：proto 里有、代码里不读，是最隐蔽的 bug 类型
