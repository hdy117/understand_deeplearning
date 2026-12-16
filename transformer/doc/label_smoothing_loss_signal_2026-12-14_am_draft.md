---
template: doc
theme: auto
title: Label Smoothing 的 Loss 与梯度信号
subtitle: 比 one-hot 更大吗？loss 值和梯度要分开回答
file: label-smoothing-loss-signal
cols: 2
source: 推导 + 本仓库 exp030 / exp032 实测（2026-12-14）
---
这个问题有两个答案，取决于问的是 loss 数值还是梯度信号。

## A 结论

```callout ok 三条结论
**Loss 值**：更大。只要模型比随机猜好（$p_y > 1/K$），就一定成立。
**梯度**：不是整体更大。低置信区更小，$p_y = 0.91$ 处为零，高置信区反向。
**本质**：LS 把目标从 one-hot 换成软标签。loss 有下限，梯度有驻点。
```

## B 目标从 one-hot 变成软标签

LS 把标签 $q$ 从 one-hot 换成软标签。常见的有两种定义。

$$
q_k = (1-\varepsilon)\mathbb{1}[k=y] + \frac{\varepsilon}{K}
$$

| 定义 | 正确类 $q_y$ | 其余类 $q_k$ | 使用者 |
|---|---|---|---|
| uniform blend | $1-\varepsilon+\varepsilon/K$ | $\varepsilon/K$ | PyTorch、本仓库 |
| exclusive blend | $1-\varepsilon$ | $\varepsilon/(K-1)$ | 部分论文与 TF 实现 |

本仓库采用 uniform 定义，`train.py:313` 就是这个式子：

```python title="train.py · mix_batch() 里的 label smoothing" src=train.py lines=311-314
```

取 $K=10$、$\varepsilon=0.1$：正确类 $q_y = 0.91$，其余 9 类各 $0.01$。

## C Loss 值：多出一个均匀项

$$
L_{\mathrm{LS}} = (1-\varepsilon)\left(-\log p_y\right) + \frac{\varepsilon}{K}\sum_{k=1}^{K}\left(-\log p_k\right)
$$

第一项是 one-hot CE 的 90%。第二项等于与均匀分布的交叉熵。

第二项遍历全部类。模型越准，非真类 $p_k$ 越小，这一项越大。

所以 LS 的 loss 有下限：交叉熵不小于目标分布的熵。one-hot 的下限是 0。

$$
H(q) = -\left(0.91\log 0.91 + 9\times 0.01\log 0.01\right) = 0.500\ \text{nats}
$$

## D Loss 曲线：模型越准，差距越大

下图固定 $K=10$、$\varepsilon=0.1$。横轴是模型给正确类的概率 $p_y$。

```chart line unit=nats
      | one-hot | LS 0.1
0.10  | 2.303   | 2.303
0.20  | 1.609   | 1.682
0.30  | 1.204   | 1.325
0.40  | 0.916   | 1.078
0.50  | 0.693   | 0.891
0.60  | 0.511   | 0.745
0.70  | 0.357   | 0.631
0.80  | 0.223   | 0.546
*0.91 | 0.094   | 0.500
0.95  | 0.051   | 0.514
0.99  | 0.010   | 0.621
```

更大的条件可以精确写出：

$$
L_{\mathrm{LS}} > L_{\mathrm{one\text{-}hot}} \iff p_y > \left(\prod_k p_k\right)^{1/K}
$$

右边是全部 $p_k$ 的几何平均。由 AM-GM，它不超过算术平均 $1/K$。

所以只要 $p_y > 1/K$，LS 的 loss 必然更大。$p_y$ 越低，两者越接近。

$p_y = 0.99$ 时差距是 61 倍：$0.010$ 对 $0.621$ nats。

## E 梯度：真类目标退到 0.91

$$
\frac{\partial L}{\partial z_k} = p_k - q_k
$$

这是 softmax 配交叉熵的标准结果。软标签也成立，因为 loss 对 $q$ 是线性的。

| 区间 | one-hot 推力 $p_y - 1$ | LS 推力 $p_y - 0.91$ |
|---|---|---|
| $p_y < 0.91$ | 负，拉向 1 | 负，绝对值更小 |
| $p_y = 0.91$ | $-0.09$ | 0，驻点 |
| $p_y > 0.91$ | 很小的负值 | 正值，往下压 |

下图是正确类 logit 上的梯度。横轴仍是 $p_y$。

```chart line
      | one-hot | LS 0.1
0.10  | -0.900  | -0.810
0.20  | -0.800  | -0.710
0.30  | -0.700  | -0.610
0.40  | -0.600  | -0.510
0.50  | -0.500  | -0.410
0.60  | -0.400  | -0.310
0.70  | -0.300  | -0.210
0.80  | -0.200  | -0.110
*0.91 | -0.090  | 0.000
0.95  | -0.050  | 0.040
0.99  | -0.010  | 0.080
```

$p_y = 0.5$ 时推力从 $0.50$ 降到 $0.41$，弱了 18%。这是 LS 训练更慢的原因。

$p_y$ 超过 0.91 后梯度翻正，把过度自信压回来。这一步是 LS 的校准功能。

梯度范数也分两区。$p_y = 0.99$ 处 LS 是 0.084，one-hot 只有 0.010。

## F 几何：margin 被钉在 4.5 nats

softmax 概率只由 logit 差决定。驻点 $p = q$ 对应固定的 logit 差：

$$
\log\frac{q_y}{q_k} = \log\frac{0.91}{0.01} = \log 91 \approx 4.51\ \text{nats}
$$

训练收敛后，正确类与其余类的 logit 差停在这个值。one-hot 没有这个上限。

所以 LS 有双重作用。校准：模型最多给 91% 置信。正则：logits 不再无限增长。

Müller 等（2019）还发现 LS 压缩同类样本的隐藏表示。这超出单点 loss 的视角。

## G 本仓库实测：exp032 对 exp030

两个配置只差 `label_smoothing`，已用 diff 验证。model config 完全相同，都开 mixup，都是 cosine 240。

| epoch | exp030 train | exp032 train | exp030 test | exp032 test | exp030 acc | exp032 acc |
|---|---|---|---|---|---|---|
| 20 | 1.207 | 1.423 | 0.727 | 0.778 | 0.755 | 0.761 |
| 40 | 1.068 | 1.313 | 0.595 | 0.698 | 0.811 | 0.799 |
| 60 | 1.009 | 1.260 | 0.456 | 0.542 | 0.857 | 0.849 |
| 85 | 0.810 | 1.106 | 0.377 | 0.453 | 0.881 | 0.880 |

train loss 全程高约 0.3。方向符合 floor 差，但幅度偏小：两个模型都还没贴到下限。

test loss 也用 one-hot CE 计算（`train.py:583`），两边可比。exp032 更高，说明输出更保守。

test acc 基本持平。exp032 只跑到 85/240 epoch，结论待定。

## H mixup 也会抬高下限

mixup 的软目标是两个 one-hot 的凸组合。即使模型完美，loss 仍等于目标的熵。

| 训练设置 | train_loss 下限（nats） | 说明 |
|---|---|---|
| 只有 one-hot | 0 | 完美模型能达到 0 |
| one-hot + LS 0.1 | 0.500 | 精确值 $H(q)$ |
| mixup，无 LS | 0.233 | 一半 batch 混合，模拟值 |
| mixup + LS 0.1 | 0.700 | 两者叠加，模拟值 |

本仓库两条路径都写了 loss。非混合路径用 `F.cross_entropy(..., label_smoothing=ε)`，混合路径手写 soft-target CE。两者语义一致：

```python title="train.py · _train_step() 的两条 loss 路径" src=train.py lines=550-559
```

### 实践清单

- 跨实验只比 test acc。要比 loss，先统一 loss 定义。
- LS 的 train loss 更高，不代表学得更差。0.7 是 floor，不是成绩。
- $\varepsilon$ 越大，驻点概率越低，正则更强，收敛更慢。
- 需要可校准的概率输出时，用 LS。只追准确率时，mixup 已经提供了大半正则。
