---
template: doc
title: warmup 和 AdamW 是什么关系
subtitle: 为什么自适应优化器特别怕起步大步走
file: warmup-and-adamw
lang: zh
date: 2026-12-13
---

一句话：AdamW 每一步的位移约是 η，和梯度大小无关。warmup 是在它还看不清梯度的那几百步里，把这个位移先调小。

## 1. 先把 AdamW 的一步拆开

AdamW 维护两个滑动平均：

$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t$$

$$v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$$

- $m$：梯度的滑动平均，负责方向。
- $v$：梯度平方的滑动平均，负责「这个参数平时梯度有多大」。

偏差修正后，参数更新是：

$$\theta_t = \theta_{t-1} - \eta \cdot \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}$$

本项目用的是 $\beta_1=0.9$、$\beta_2=0.95$、$\eta=3\times10^{-4}$、$\epsilon=10^{-8}$，weight decay 0.05。

注意 $\beta_2=0.95$，不是 PyTorch 默认的 0.999。所以 $v$ 的记忆约 20 步，不是 1000 步。这个细节后面会用到。

## 2. 关键：步幅被归一化了

对一个梯度方向稳定的参数，$m$ 和 $\sqrt{v}$ 都正比于梯度尺度。相除之后，尺度被抵消：

$$\frac{\hat m}{\sqrt{\hat v}} \approx \mathrm{sign}(g) \quad\Rightarrow\quad |\Delta\theta| \approx \eta$$

不管这个参数的梯度是 $10^{-2}$ 还是 $10^{-5}$，只要方向稳定，每步都走 $\eta$。

这就是 AdamW 和 SGD 最根本的区别：

| | SGD | AdamW |
|---|---|---|
| 更新 | $\eta g$ | $\eta \cdot \hat m/\sqrt{\hat v}$ |
| 梯度很小时 | 步子自动变小 | 步子仍然约等于 $\eta$ |
| 谁决定绝对步幅 | 梯度大小 + η | 只有 η |

SGD 里，「梯度小」本身就是刹车。AdamW 把梯度大小除掉了，刹车也就没了。

更准确地说，$\hat m/\sqrt{\hat v}$ 衡量的是**梯度信噪比** $\mu/\sqrt{\mu^2+\sigma^2}$，不是梯度大小。方向越稳定，比值越接近 1。纯噪声的均值是 0，但单步比值仍有约 $1/\sqrt{k}$ 的波动；第 1 步 $k=1$，波动就是满格。

## 3. 第 1 步：分子分母互相抵消，只剩符号

第 1 步没有历史。偏差修正后：

$$\hat m_1 = g_1,\qquad \hat v_1 = g_1^2$$

所以：

$$\frac{\hat m_1}{\sqrt{\hat v_1}+\epsilon} \approx \mathrm{sign}(g_1) \quad\Rightarrow\quad \Delta\theta_1 \approx -\eta\cdot\mathrm{sign}(g_1)$$

- 梯度是 0.1 还是 0.0001，这一步都走 $\eta$。
- 大小被分子分母抵消掉，只剩方向。
- 而这个方向，是单个 batch 的梯度符号。

小梯度有两种：真的小（方向稳定），或者只是这个 batch 的噪声。第 1 步分不清这两种情况，只能一律按满步幅走。

Bias correction 修的是期望，不是方差。$\hat v_1$ 确实是无偏估计，但它只见过一个样本，方差极大。它可能恰好比真实尺度小 100 倍。

| 玩具数字（量级示意） | 值 |
|---|---|
| 学习率 η | 3e-4 |
| 初始化标准差 | 0.02 |
| 第 1 步每个参数的位移 | η = 3e-4，即初始化的 1.5% |
| 若第一个 batch 的梯度只有典型值的 1/100 | √v 低估 100 倍，步幅比校准后大 100 倍 |

## 4. 初始化为什么经不起这一推

这个模型的初始化不是随手写的：

- 权重 std = 0.02（GPT-2 风格）
- LayerNorm 的 gain 初始化为 1
- attention logits 初始接近 0，softmax 接近均匀分布

这些设置让前向和反向的信号尺度保持稳定。它们假设每一步只做很小的扰动。

没有 warmup 时，第 1 步就给所有参数一个 ±η 的位移。方向来自单个 batch 的噪声，大小却是满的。多层叠加之后，attention 可能过早进入两种坏状态：

- **饱和**：softmax 几乎 one-hot，梯度很小，学不动。
- **塌缩**：所有 head 几乎一样，表达力被浪费。

一旦进去，后面的 cosine 衰减也拉不出来。这就是「坏盆地」：loss 正常下降，train_acc 却上不去。

```callout info 这是解释，不是证明
这里的机制是合理解释。证明 warmup 有用的是 exp009 vs exp011 的对照：两者只差 warmup 这一个变量。
```

```flow TB
Start -> Full lr from step 0: no warmup
Full lr from step 0 -> Noisy full-size steps
Noisy full-size steps -> Early saturation / bad basin
Early saturation / bad basin -> Low train acc
Start -> Small lr for 300 steps: warmup
Small lr for 300 steps -> Calibrated v
Calibrated v -> Full lr after step 300
Full lr after step 300 -> Good basin
Good basin -> High train acc
```

## 5. warmup 把刹车装回起步阶段

exp011 的 warmup：前 300 步，lr 从 1e-6 线性升到 3e-4。

| batch | lr | 相对满值 |
|---|---|---|
| 1 | 1e-6 | 1/300 |
| 20 | 2e-5 | 1/15 |
| 100 | 1e-4 | 1/3 |
| 300 | 3e-4 | 1 |

- 第 1 步只有满值的 1/300。即使方向是噪声，伤害也被压小。
- $\beta_2=0.95$，$v$ 的记忆约 20 步。到第 20 步，$v$ 已经见过 20 个 batch，尺度估计可靠得多。
- 到第 100 步，lr 还只有满值的 1/3；到第 300 步才完全放开。
- 300 步约等于 1.5 个 epoch（196 batch/epoch），所以 warmup 覆盖前一个半 epoch。

warmup 没有改变 AdamW 的公式。它只是用 $\eta$ 这个唯一的旋钮，在统计量不可靠时把步幅压小。

## 6. 为什么不能直接把 lr 调小

- 把 lr 全程设成 1e-5：早期安全，但中后期也慢 30 倍，40 epoch 内学不完。
- warmup 只慢开头：开头小步校准，中段满速，结尾 cosine 再收小。
- 所以 lr 曲线是一条「信任曲线」：开头不信任统计量，中段信任梯度，结尾只需微调。

## 7. 对照实验的指纹

exp009 和 exp011 只差 warmup，其他配置相同：

| | exp009 无 warmup | exp011 有 warmup |
|---|---|---|
| epoch 1 test_acc | 0.3210 | 0.2523 |
| best test_acc | 0.6665 | **0.7278** |
| train_acc@40 | 0.7379 | **0.8546** |

- epoch 1：无 warmup 反而更高。步子大，先跑得快。
- epoch 6 起：有 warmup 反超，之后领先 6 到 7 个点。
- 最终：train_acc 差 11.7 个点。这不是 test 波动，是模型在训练集上就没学好。

```chart line unit=%
       | exp009 no warmup | exp011 warmup
1      | 32.10 | 25.23
6      | 48.63 | 54.18
11     | 55.07 | 61.86
21     | 61.57 | 68.63
40     | 66.53 | 72.67
```

这就是「起步最快、终点最低」的指纹：早期步子太大，冲进了坏地方。

## 8. 一句话总结

```callout ok 记住这三句
1. AdamW 的步幅约等于 η，梯度大小被 √v 除掉了。
2. 第 1 步的 v 只见过一个 batch，方向可能是噪声，步幅却是满的。
3. warmup 在统计量校准好之前把 η 调小，之后再把刹车松开。
```

常见误区：

- **「warmup 是为了防 loss 爆炸」**：这里 loss 从没爆炸，坏的是收敛到的位置。
- **「Adam 有 bias correction，早期没问题」**：它只修均值，不修方差。
- **「warmup 让模型学得慢」**：它只让开头慢，换来后面更快、更高。

AdamW 像一台定步幅行走的机器：不管坡陡坡缓，每步都迈 η。刚下地时它还看不清路。warmup 就是先迈小碎步，等看清了再恢复正常步幅。

所以 warmup 和 AdamW 不是两个独立技巧的叠加。warmup 是 AdamW 归一化步幅的起步离合器。
