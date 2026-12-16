---
template: doc
theme: auto
title: LR 的余弦衰减公式
subtitle: 本仓库 plain cosine 与 warm restart 两条路径的实现、推导与实测
file: cosine-lr-schedule
cols: 2
source: train.py:108-229 + exp027 / exp030 实测（2026-12-14）
---
本仓库的 cosine 调度写在 `train.py:108-229` 的 `LRSchedulerFactory`。它有两个变体：plain cosine 与 warm restart。

## A 核心公式

主调度每一步的 lr：

$$
\text{lr}(s) = \eta_{\min} + (\eta_{\max} - \eta_{\min})\cdot \frac{1}{2}\left[1 + \cos\left(\pi \cdot \frac{s}{T}\right)\right]
$$

- $s$：进入主调度后的步数，从 0 开始。
- $T$：主调度覆盖的总步数。启用 warmup 时 $T = $ 总步数 $-$ warmup 步数。
- $\eta_{\max}$：`train_config.json` 里的 `lr`。
- $\eta_{\min}$：`lr_eta_min`，默认 $10^{-6}$。

$s = 0$ 时值等于 $\eta_{\max}$。$s = T$ 时值等于 $\eta_{\min}$。

代码先把 $\eta_{\min}$ 换算成相对比例，再交给 `LambdaLR`：

```python title="train.py · plain cosine" src=train.py lines=219-229
```

`min(1.0, ...)` 把超出周期的步数钉在 $\eta_{\min}$，防止 lr 回升。

## B warmup 段

前 $W$ 步线性爬升，之后切给主调度：

$$
\text{lr}(s) = \eta_{\max}\cdot\frac{s+1}{W}, \qquad 0 \le s < W
$$

```python title="train.py · warmup 与 SequentialLR 拼接" src=train.py lines=177-192
```

```flow LR
TrainConfig -> LRSchedulerFactory
LRSchedulerFactory -> Linear warmup
LRSchedulerFactory -> Cosine main
Linear warmup -> SequentialLR
Cosine main -> SequentialLR
SequentialLR -> optimizer.step
```

三个细节：

1. 起点是 $\eta_{\max}/W$，不是 0。
2. 主调度在 warmup 结束后从第 0 步重新计数。
3. `SequentialLR` 用一个 milestone 完成切换。

取 `cfg/exp030-train.json` 的数值：$W=300$、$\eta_{\max}=3\times10^{-4}$。第一步的 lr 恰为 $10^{-6}$。

## C warm restart 变体

`LR_SCHEDULER_WARM_RESTART` 直接调用 PyTorch 的 `CosineAnnealingWarmRestarts`：

$$
\text{lr}(s) = \eta_{\min} + (\eta_{\max}-\eta_{\min})\cdot\frac{1}{2}\left[1+\cos\left(\pi\cdot\frac{T_{\text{cur}}}{T_i}\right)\right],\quad T_i = T_0 \cdot t_{\text{mult}}^{\,i}
$$

```python title="train.py · warm restart" src=train.py lines=213-217
```

$T_0 = $ `lr_period_epochs` $\times$ `steps_per_epoch`。exp027 是 $20 \times 195 = 3900$ 步，每 20 个 epoch 重启一次。$t_{\text{mult}}$ 控制周期是否逐轮变长。

| 调度 | 衰减次数 | 适用预算 | 本项目用法 |
|---|---|---|---|
| plain cosine | 整个训练 1 次 | 短（≤ 100 epoch） | ok 短预算默认 |
| warm restart | 每周期 1 次 | 长（100+ epoch） | ok 长训练 |
| none | 0 次 | 只做对照 | no |

## D 实测：plain cosine（exp030）

exp030：d256、6 层、BN stem、cosine 240 epoch。纵轴单位 $10^{-4}$。

```chart line
1   | 1.96
11  | 2.99
21  | 2.95
31  | 2.89
41  | 2.80
51  | 2.69
61  | 2.56
71  | 2.42
81  | 2.25
91  | 2.08
101 | 1.89
111 | 1.70
121 | 1.50
131 | 1.30
141 | 1.11
151 | 0.93
161 | 0.75
171 | 0.59
181 | 0.44
191 | 0.31
201 | 0.20
211 | 0.12
221 | 0.06
231 | 0.02
240 | 0.01
```

第一个点落在 warmup 里，所以只有 $1.96\times10^{-4}$。第 2 个 epoch 起才到顶。

## E 实测：warm restart（exp027）

exp027 与 exp030 的 model config 完全相同，只差调度器，已用 diff 验证。前 40 epoch 每 2 epoch 取一点。

```chart line
1  | 1.96
3  | 2.96
5  | 2.78
7  | 2.48
9  | 2.09
11 | 1.63
13 | 1.16
15 | 0.73
17 | 0.37
19 | 0.13
21 | 0.02
23 | 2.96
25 | 2.78
27 | 2.48
29 | 2.09
31 | 1.63
33 | 1.16
35 | 0.73
37 | 0.37
39 | 0.13
```

每个周期末 lr 跌到 $\eta_{\min}$，下一周期立刻回到 $\eta_{\max}$。锯齿就是 restart 本身。

## F 公式对账

拿 exp030 的实测值验证公式。常数：$W=300$、$T=46500$、每 epoch 195 步。

| epoch | 观测 lr | 公式值 | 一致 |
|---|---|---|---|
| 2 | 3.000e-4 | 3.000e-4 | ok |
| 11 | 2.988e-4 | 2.988e-4 | ok |
| 61 | 2.564e-4 | 2.564e-4 | ok |
| 121 | 1.500e-4 | 1.500e-4 | ok |
| 181 | 4.393e-5 | 4.393e-5 | ok |
| 240 | 1.000e-6 | 1.000e-6 | ok |

一处细节：`epoch/lr` 在 epoch 结束时记录（`train.py:633`）。`history.json` 的 `lr` 记录 epoch 开始时的值（`train.py:597`）。两者差一个 epoch，源码注释专门说明了这一点。

## G 为什么用余弦

余弦曲线两端斜率都是 0：

$$
\frac{d\,\text{lr}}{ds} = -(\eta_{\max}-\eta_{\min})\frac{\pi}{2T}\sin\left(\frac{\pi s}{T}\right)
$$

- $s=0$ 处斜率为 0：训练初期 lr 变化慢。
- $s=T$ 处斜率为 0：末期小步长停留久，便于收敛。
- 中段 $s=T/2$ 处斜率最大：衰减集中在中间。

| 形状 | 起点斜率 | 终点斜率 | 中段 |
|---|---|---|---|
| 线性 | 常数 | 常数 | 均匀下降 |
| 余弦 | 0 | 0 | 先缓、中间最陡、末尾又缓 |

线性衰减在末期仍以恒定速率下降。余弦把最后一段步长拉长，这是 SGDR（Loshchilov & Hutter, 2016）采用余弦的理由之一。

## H 参数速查

| 参数 | 配置字段 | 作用 |
|---|---|---|
| $\eta_{\max}$ | `lr` | 余弦顶 |
| $\eta_{\min}$ | `lr_eta_min` | 余弦底，默认 1e-6 |
| $W$ | `warmup_steps` | 线性预热步数 |
| 周期 | `lr_period_epochs` | warm restart 的 $T_0$ |
| 周期增长 | `lr_t_mult` | $T_i = T_0\cdot t_{\text{mult}}^{i}$ |

$T$ 的换算要用 `steps_per_epoch`。CIFAR-10 有 50k 训练图，batch 256，`drop_last=True`（`data.py:158`），所以是 195 步/epoch。

```callout info 一句话
两个变体共用同一条余弦公式，只是周期不同：plain 整个训练一个周期，warm restart 每 N 个 epoch 一个周期。
```
