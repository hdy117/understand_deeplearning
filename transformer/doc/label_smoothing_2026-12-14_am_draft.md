---
template: doc
title: Label smoothing 是什么
subtitle: 把 one-hot 目标压软一点，换取更好的校准和泛化
file: label-smoothing
lang: zh
date: 2026-12-14
---

一句话：label smoothing 把训练目标从「答案 100%、其他 0%」改成「答案 90%、其他各 1%」，让模型不必把 logits 推到无穷大，从而更稳定、更不容易过拟合。

## 1. 原来的目标

普通交叉熵用 one-hot 标签：

$$q_i = \begin{cases} 1 & i = y \\ 0 & i \ne y \end{cases}$$

要让它最小，模型必须让正确类的概率趋近 1，也就是对应的 logit 要跑到 $+\infty$。这件事在数学上永远没有终点，所以训练越久，logits 越大、模型越自信——哪怕样本本身有噪声、有歧义。

## 2. 换成软目标

label smoothing 引入一个很小的 $\epsilon$（常用 0.1），把目标改成：

$$q_i = \begin{cases} 1 - \epsilon + \epsilon/K & i = y \\ \epsilon/K & i \ne y \end{cases}$$

K 是类别数（CIFAR-10 是 10）。$\epsilon = 0.1$ 时，正确类是 0.91，其余 9 类各 0.01，加起来正好 1。

损失变成：

$$\mathcal{L} = -\sum_{i=1}^{K} q_i \log p_i = -(1-\epsilon)\log p_y - \frac{\epsilon}{K}\sum_{i \ne y}\log p_i$$

第二项会把所有「错误类」的概率一起往上抬——这正是关键：模型不再只被要求「把对的那个推到 1」，还被要求「别把其他类压到 0」。

## 3. 最优解变了

对比一下最优概率：

```chart bar unit=%
       | target class | each other class
one-hot 最优      | 100 | 0
LS 最优 (eps=0.1) | 91   | 1
```

模型的最优输出不再是 $p_y = 1$，而是 $p_y \approx 1 - \epsilon + \epsilon/K$。**置信度被封了顶**，logits 不需要无限增长，梯度的「推无穷」压力消失。

## 4. 为什么这样更好

```flow TB
Start -> One-hot target
One-hot target -> Push logits to infinity
Push logits to infinity -> Overconfident model
Overconfident model -> Poor calibration, sharper overfit
Start -> Soft target: label smoothing
Soft target: label smoothing -> Bounded confidence
Bounded confidence -> Better calibrated
Bounded confidence -> Less overfit on noisy labels
```

三个具体机制：

- **校准（calibration）**：模型的「我 95% 确定」更接近真实的 95% 正确率。one-hot 训练出来的模型通常严重过度自信。
- **抗标签噪声**：CIFAR-10 本身约有 0.5% 的标签错误。软目标不会让模型把这些错标样本背到极端置信度。
- **正则化 logits**：相当于对输出层加了一个「不许太大」的约束，train-test gap 通常变小。

## 5. 在我们这套配方里的特殊情况

我们已经在用 **MixUp / CutMix**，它们产生的也是**软目标**（两张图按 λ 混合，标签也按 λ 混合）。所以 label smoothing 和它们是部分重叠的：

| batch 类型 | 现在的目标 | 加 LS 后 |
|---|---|---|
| 未混合（50%） | one-hot | 软目标（ε=0.1） |
| MixUp / CutMix（50%） | λ 混合的 one-hot | λ 混合的软目标 |

实现上只要在构造软目标时**先对每一张图做 LS，再做 λ 混合**：

$$q = \lambda \cdot \text{LS}(y_a) + (1-\lambda) \cdot \text{LS}(y_b)$$

这样两种情况都覆盖了。代码量很小：未混合分支给 `F.cross_entropy` 加 `label_smoothing=0.1`；混合分支在 one-hot 上加平滑项。

## 6. 预期与现实

- **典型增益**：+0.2~1 pt accuracy，但 **test loss 和 ECE 的改善通常更明显**——它是校准工具，不一定是精度工具。
- **在有 MixUp 的配方里，边际收益会变小**：软目标这件事已经做了一半。我们的 exp022 vs exp023 显示 MixUp/CutMix 值 +1.24 pt；LS 叠加在上面预期只值 **+0.2~0.6 pt**。
- **ε 怎么选**：0.1 是默认；类别多（1000 类）时常用 0.1，类别少（10 类）也可以 0.1。ε 太大（如 0.3）会让模型欠拟合、精度下降。
- **成本**：训练时间零增加，只是目标分布换一下。

```callout info 一句话
label smoothing 不是在教模型「别类的可能性」，而是在告诉它「你没有必要 100% 确定」。在带噪声的数据上，这份谦虚通常能换来更稳的泛化。模型说得没那么满，置信度反而更接近真相。
```

## 7. 和本项目的结合方式

当前 `train.py` 的 `_train_step` 有两条分支：

```text
if use_mixup_cutmix and sampled:    soft-target CE with lam-mixed one-hot
else:                               F.cross_entropy(logits, labels)
```

加 LS 的最小改动：

```text
非混合分支:  F.cross_entropy(logits, labels, label_smoothing=0.1)
混合分支:    soft = lam * smooth(one_hot(labels)) + (1-lam) * smooth(one_hot(labels[perm]))
```

其中 `smooth(t) = (1 - eps) * t + eps / K`。然后再跑 exp032（在 exp031 基础上加 LS），预期 **0.94 → 0.942~0.945**，test loss 从 0.223 再降一点。
