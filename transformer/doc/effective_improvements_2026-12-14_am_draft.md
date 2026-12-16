---
template: doc
title: 哪些改进真的有效
subtitle: CIFAR-10 ViT 复盘（exp001 ~ exp048）
file: effective-improvements
lang: zh
date: 2026-12-14
---

一句话：从 0.6665 到 **0.9522**，靠的是四件事：Conv stem 加 BatchNorm（+7.6）、warmup 回归（+6.1）、强增强加长训练（+3.6）、CCT 风格 tokenizer（+1.2）。加宽加深是锦上添花；切细 patch、复杂化 stem 则是负收益。

## 0. 排行榜

| 改动 | 最干净的对照 | 增益 | 代价 | 可信度 |
|---|---|---|---|---|
| **Conv stem 后加 BatchNorm2d** | exp022 → exp027（6L d256） | **+7.64 pt** | 几乎为零，还快 2 倍 | 极高 |
| **warmup 300 步** | exp009 → exp011（40 epoch） | **+6.1 pt** | 1.5 epoch | 高，但旧配方 |
| **训练 60 → 120 epoch** | exp017 → exp018 | **+4.6 pt** | 时间翻倍 | 高 |
| **d_model 128 → 256**（有 BN） | exp026 → exp027 | **+3.76 pt** | 时间约 2 倍 | 高 |
| **强增强 + 长训练** | exp019 → exp021 | **+3.61 pt** | +40 epoch | 中（混杂） |
| **深度 6 → 12 层**（d128 + BN） | exp026 → exp025 | +1.54 pt | 时间 4.7 倍 | 高 |
| **d_model 256 → 384**（有 BN） | exp029 → exp031 | **+1.39 pt** | 35 → 62 min | 高 |
| **MixUp/CutMix**（RandAug 之上） | exp022 vs exp023 | +1.24 pt | 前期更慢 | 中 |
| **CCT tokenizer**（k3s1 + BN + ReLU + MaxPool，256 token） | exp040 → exp043 | **+1.18 pt** | 时间 3.6 倍 | 高 |
| **lr 5e-4 + warmup 10 ep** | exp032 → exp034 | **+0.93 pt** | 更快（20 vs 27 min） | 高 |
| **240 → 300 epoch** | exp027 → exp029 / exp043 → exp044 | +0.62~0.67 pt | +20 min | 中（已衰减） |
| **label smoothing 0.1**（MixUp 之上） | exp030 → exp032 | +0.15 pt | 免费 | 中（噪声内） |
| **GQA（n_kv_head=3）** | exp044 → exp045 | +0.04 pt（打平） | 参数 −8.3% | 高 |
| **SeqPool（可学习加权池化）** | exp045 → exp046 | **+0.38 pt** | +193 参数 | 中高（1.5σ） |
| **FFN 4× → 2×** | exp046 → exp047 | **−0.48 pt** | 参数 −36%、时间 −20% | 高（trade-off） |
| **CIFAR mean/std 归一化** | exp046 → exp048 | **0.00 pt（打平）** | 无 | 高（前期更快） |
| **单周期 cosine vs 重启** | exp030 vs exp027 | **+0.02 pt（打平）** | 无 | 高 |
| **eta_min 1e-6 → 1e-5** | exp034 → exp035 | **打平** | 无 | 高 |
| **warmup 10 → 20 epoch** | exp035 → exp036 | 打平 | 无 | 高 |
| **单层 → 两层 stride-2 stem** | exp035 → exp038 | 打平（−0.22 pt） | +2 min | 高 |
| **去掉 MixUp/CutMix**（保留 LS） | exp032 → exp033 | **−2.02 pt** | 更快 | 高（负收益） |
| **末段关 MixUp**（mixup_off_epoch） | exp040 → exp041 / exp042 | −0.30 / −0.02 pt | 无 | 高（无效） |
| **patch 4 → 2**（256 token） | exp027 → exp028 | **−1.96 pt** | 时间 4.4 倍 | 高（负收益） |
| **stem 加 1×1 残差块** | exp035 → exp037 | **−2.25 pt** | +0.5 min | 高（负收益） |

增益不能直接相加：它们来自不同基线，而且互相有条件依赖。

## 1. BatchNorm stem：最大的一刀

把 `Conv2d(3→D, k=4, s=4)` 的输出先过一层 `BatchNorm2d(D)`，再 flatten 成 token。两处独立复现：

```chart bar unit=pt
       | test_acc
*exp027 6L d256 + BN | 92.03
exp022 6L d256 no BN | 84.39
exp026 6L d128 + BN  | 88.27
exp021 6L d128 no BN | 81.50
```

- 6L d128（1.20M）：0.8150 → **0.8827**，**+6.77 pt**
- 6L d256（4.75M）：0.8439 → **0.9203**，**+7.64 pt**

为什么有效：

- **Conv stem 的输出尺度不受控**。初始化 std 0.02、输入在 [0,1]，stem 输出的逐通道方差可以差几个数量级。
- **LayerNorm 只做逐 token 归一化**，管不到通道之间的尺度差异；BN 按通道、跨位置统计，正好补上。
- **附带提速**：d256 从 13.1 秒/epoch 降到 6.6 秒/epoch。

```flow TB
Start -> Conv stem
Conv stem -> Two paths
Two paths -> Raw features: no BN
Raw features -> Unstable channel scales
Unstable channel scales -> Slow, worse basin
Two paths -> BatchNorm2d: with BN
BatchNorm2d -> Consistent scales
Consistent scales -> Fast start, better basin
```

早期指纹：exp027 在 epoch 20 就到 0.7602，exp022 同 epoch 只有 0.6025。**起步就不一样。**

## 2. warmup：+6.1 pt，但只在旧配方下验证过

```chart line unit=%
       | exp009 no warmup | exp011 warmup 300
1      | 32.10 | 25.23
6      | 48.63 | 54.18
11     | 55.07 | 61.86
21     | 61.57 | 68.63
40     | 66.53 | 72.67
```

AdamW 每步位移约等于 η，和梯度大小无关；第 1 步的 v 只见过一个 batch，方向可能是噪声。warmup 在统计量校准好之前把步幅压小（详见 warmup 专题文档）。

边界：**+6.1 pt 是在 40 epoch、无 BN、无增强的旧配方下测的**。当前 240 epoch + BN + 强增强的配方里没有重测过。

## 3. 数据增强：固定预算小，长训练大

| 对照 | 设置 | 结果 | 差 |
|---|---|---|---|
| exp019 vs exp020 | 同为 160 epoch | 0.7789 vs 0.7856 | +0.67 pt |
| exp022 vs exp023 | 240 ep，全增强 vs 仅 RandAug | 0.8439 vs 0.8315 | +1.24 pt |
| exp019 vs exp021 | 200 ep 无增强 vs 240 ep 全增强 | 0.7789 vs 0.8150 | +3.61 pt |

```callout info 关键机制
增强不是直接涨点，而是把过拟合的墙往后推：无增强时 train_acc 到 0.94 就停涨；有增强后 train_acc 只有 0.63~0.80，240 epoch 还在涨。
```

MixUp/CutMix 的曲线会交叉：前 140 epoch 只开 RandAugment 反而更快（epoch 40 领先 4.7 pt），160~180 epoch 打平，之后全增强反超。**短预算别开，长预算才回本。**

## 4. 训练长度：早期最便宜，之后递减

| 阶段 | 模型 | 增益 |
|---|---|---|
| 60 → 120 epoch | 6L d128，无增强 | +4.63 pt |
| 120 → 200 epoch | 同上 | +0.87 pt |
| 160 → 240 epoch | 6L d128，全增强 | +2.94 pt |
| 240 → 300 epoch | 6L d256 + BN，全增强 | +0.62 pt |

「增强」和「长训练」是一对组合：单开任何一个，收益都有限。但拉长也有尽头——exp029 的后三个周期 best 是 0.9248 / 0.9243 / 0.9265，每周期约 +0.2 pt 且不再单调，**300 epoch 左右是实际拐点**。

## 5. 宽度 vs 深度

| 方向 | 对照 | 增益 | 时间 |
|---|---|---|---|
| 宽度 d128 → d256 | exp026 → exp027（有 BN） | **+3.76 pt** | 13.4 → 27.1 min |
| 宽度 d128 → d256 | exp021 → exp022（无 BN） | +2.89 pt | 15.1 → 55.1 min |
| 宽度 d256 → d384 | exp029 → exp031（有 BN） | **+1.39 pt** | 34.7 → 62.4 min |
| 深度 6 → 12 层 | exp026 → exp025（d128 + BN） | +1.54 pt | 13.4 → 62.7 min |

两个反直觉的点：

- **加 BN 之后宽度收益反而变大**：之前「宽度收益递减」只成立于无 BN 的坏条件。
- **有 BN 时宽度远比深度划算**：4.75M 的 6L d256（27 分钟，0.9203）超过 2.39M 的 12L d128（63 分钟，0.8981）；再往上 d384（10.7M，62 分钟）还能拿 +1.39 pt。

## 5.5 lr 与 warmup：最后一个有效的超参

| 实验 | lr | warmup | best test | 说明 |
|---|---|---|---|---|
| exp032 | 3e-4 | 1.5 epoch | 92.20 | 旧配方 |
| *exp034 | **5e-4** | **10 epoch** | **93.13** | **+0.93 pt**，且更快 |
| exp035 | 5e-4 | 10 epoch | 93.13 | eta_min 1e-5，与 exp034 相同 |
| exp036 | 5e-4 | 20 epoch | 93.04 | 更长 warmup 无收益 |

- **高 lr 需要长 warmup 配套**：exp034 前 10 个 epoch 明显落后，epoch 40 反超，之后全程领先约 1 pt。
- **10 epoch 是甜点**：20 epoch 把有效学习时间挤掉 10 个 epoch，终点没有补偿。
- **eta_min 已经不重要**：1e-6 与 1e-5 best 完全相同，最后 40 个 epoch 对最终精度贡献很小。
- 这和 CCT 的配方一致（lr 5.5e-4、warmup 10 epoch）：这个规模下，**优化器「跑满」比精细调度更重要**。

## 6. 无效或负面的改动

| 改动 | 结论 |
|---|---|
| **patch 4 → 2** | **−1.96 pt，还慢 4.4 倍**（0.9203 → 0.9007，27 → 116 分钟） |
| **stem 加 1×1 残差块** | **−2.25 pt**（0.9313 → 0.9088），train_acc 终点几乎相同，属于优化路径扰动 |
| **单层 → 两层 stride-2 stem** | 打平（−0.22 pt），每 epoch 慢 0.6 秒；中间 16×16 分辨率没有价值 |
| **去掉 MixUp/CutMix（保留 LS）** | **−2.02 pt**（0.9220 → 0.9018），train_acc 冲到 0.973 |
| **eta_min 1e-6 → 1e-5** | 完全打平（best 都是 0.9313） |
| **warmup 10 → 20 epoch** | 打平、略负（0.9313 → 0.9304） |
| GELU vs ReLU | 不是杠杆，差异随宽度翻转（d384 下 ReLU 好 1.05 pt） |
| warm restart（短预算） | 40 epoch 下无收益，中段更差 |
| warm restart → 单周期 cosine | 240 epoch 下打平（0.9203 vs 0.9205） |
| flash attention | 精度等价（0.93σ），只买速度和显存 |
| gradient checkpointing | 数学精确等价，只买显存 |

## 7. 加速项：不涨点，但让实验做得起

| 项 | 收益 |
|---|---|
| flash attention（SDPA） | 2.1× 快，省 1.8 GB |
| gradient checkpointing | 显存 4.7 GB → 1.38 GB |
| BatchNorm stem | 附带约 2× 加速（d256） |
| torch.compile + bf16 autocast | 吞吐约 +50% |

## 8. 当前最佳配方

**总冠军是 exp046：9L d192 + CCT tokenizer + GQA(3 KV head) + SeqPool + 300 epoch，0.9522，3.68M 参数，97.5 分钟。**
同配方的 mean pool 版 exp045 是 0.9484、MHA 版 exp044 是 0.9480——SeqPool 补了 +0.38 pt，GQA 白省 8.3% 参数。

```text
模型：  CCT tokenizer（stem_cct）
          Conv2d(3→192, k=3, s=1, p=1) → BatchNorm2d(192) → ReLU
          → MaxPool2d(k=3, s=2, p=1)            # 32×32 → 16×16
          → flatten → 256 token
        9 层，d_model=192，n_head=6（head_dim 32），FFN 4×（768），GELU
        GQA：n_kv_head=3（每 2 个 q head 共享 1 组 KV）
        flash attention(SDPA, enable_gqa) + out_proj
        sinusoidal PE，Pre-LN，eps 1e-5
        SeqPool：Linear(192→1) 打分 → softmax → 加权求和
训练：  AdamW，lr 5e-4，wd 0.05，betas (0.9, 0.95)，grad clip 1.0
        warmup 10 epoch（1950 步）→ 单周期余弦衰减到 1e-5
        300 epoch，batch 256，bf16，torch.compile，grad ckpt
        RandAugment(2, 9) + RandCrop(4, reflect) + Flip
        MixUp/CutMix（mix_prob 0.5，α 0.8 / 1.0，全程开启）+ label smoothing 0.1
结果：  test_acc 0.9522，3.68M 参数，97.5 分钟，test loss 0.2563
```

**性价比版本（19.8 分钟）是 exp035：6L d256 + 单层 Conv+BN stem，0.9313。** 结构是 `Conv2d(3→256, k=4, s=4) + BN`、64 token、6 层 d256、MHA、240 epoch。

另外三条中间点：exp045（CCT + GQA + mean pool，300 ep，0.9484，94 分钟）、exp043（CCT stem，240 ep，0.9413，76 分钟）、exp031（6L d384 默认 stem，300 ep，0.9404，62 分钟）。

```bash
# 总冠军（98 分钟）
python train.py --model-config cfg/exp046-model.json \
                --train-config cfg/exp046-train.json
# 性价比版（20 分钟）
python train.py --model-config cfg/exp035-model.json \
                --train-config cfg/exp035-train.json
```

## 8.5 stem 消融：不是越复杂越好，而是「局部感受野 + 归一化」最好

| 实验 | stem 结构 | best test | 结论 |
|---|---|---|---|
| exp035 | 单层 `Conv(k=4, s=4) + BN`（64 token） | 0.9313 | 基线 |
| exp038 | 两层 stride-2（3→128→256）+ BN（64 token） | 0.9291 | 打平 |
| exp037 | stride-4 → 1×1 残差块 → 1×1 投影（64 token） | 0.9088 | **−2.25 pt** |
| exp040 | 同 exp035 的 stem（9L d192，64 token） | 0.9295 | 与 exp035 打平 |
| **exp043** | **CCT tokenizer：k3s1 + BN + ReLU + MaxPool（256 token）** | **0.9413** | **+1.18 pt** |

关键差异在**卷积感受野**：exp038 两层都是 2×2 不重叠卷积，等于「硬切两刀」，没有局部感受野；exp043 用 3×3 stride-1 保持 32×32，每个输出看到周围像素，再用 maxpool 下采样。exp028（patch2、256 token、单层 stride-2 硬切）掉 1.96 pt，从反面印证：**token 多但没有重叠感受野是亏的**。

## 8.6 GQA：训练无损的参数削减

exp044（MHA，6 KV head，4.01M）→ exp045（GQA，3 KV head，3.68M）：best 0.9480 → 0.9484，参数 −8.3%。最后 20 epoch 均值 0.9462 → 0.9463，训练速度几乎不变（19.0 → 18.8 秒/epoch）。**训练阶段是白拿的参数削减，真正收益在推理时的 KV cache 减半。**

## 8.5 stem 消融：结构越简单越好

| 实验 | stem 结构 | best test | train@end | 结论 |
|---|---|---|---|---|
| **exp035** | 单层 `Conv(k=4, s=4) + BN` | **93.13** | 83.31 | 基准 |
| exp038 | 两层 stride-2（3→128→256）+ BN | 92.91 | 84.22 | 打平（−0.22 pt） |
| exp037 | stride-4 → 1×1 残差块 → 1×1 投影 | 90.88 | 82.99 | **−2.25 pt** |

- **两段下采样没用**：exp038 中间多出一层 16×16 分辨率，但每个 epoch 慢 0.6 秒、精度还略低。
- **1×1 残差块有害**：exp037 的 train_acc 和 exp035 几乎相同，test 却掉 2.25 pt——参数不是容量，是优化路径的扰动。
- 结论：**单层 Conv+BN 是 stem 的最优解**；代码里的多段/残差分支已移除，只保留 `stem_batchnorm` 开关。

## 8.6 GQA 与 SeqPool：CCT 架构的两块拼图

**GQA（exp044 → exp045）**：MHA 6 KV head → GQA 3 KV head，best 0.9480 → 0.9484，参数 4.01M → 3.68M（−8.3%），速度不变。训练阶段是白拿的参数削减，真正收益在推理 KV cache。

**SeqPool（exp045 → exp046）**：mean pool → `Linear(192→1)` 打分 + softmax + 加权求和。

| 对照 | best | 最后 20 ep 均值 | test loss |
|---|---|---|---|
| exp045 mean pool | 94.84 | 94.63 | 0.2625 |
| **exp046 SeqPool** | **95.22** | **95.08** | **0.2563** |

- **+0.38 pt best / +0.45 pt 均值**，约 1.5σ——方向可信，但不算强显著；
- 后段每个 20-epoch 窗口都稳定高出 0.34~0.41 pt，不是单点噪声；
- 代价是一个 193 参数的线性层，训练多 4 分钟。

机制：mean pool 把 256 个 token 等权平均，SeqPool 让模型自己学「哪些 patch 重要」。CCT 原论文用它替代 [CLS]；我们原本没有 [CLS]、用等权 mean pool，所以这里是补上了这一块。

## 8.7 FFN 倍率：CCT 用 2×，但我们需要 4×

| 对照 | best | 最后 20 ep 均值 | test loss | 参数 | 时间 |
|---|---|---|---|---|---|
| **exp046 FFN 4×** | **95.22** | **95.08** | **0.2563** | 3.68M | 97.5 min |
| exp047 FFN 2× | 94.74 | 94.58 | 0.2638 | **2.35M** | **78.5 min** |

- **代价 0.48~0.50 pt**（约 2σ）：FFN 4× 的额外容量真有用；
- **train_acc 终点几乎重合**（0.8012 vs 0.8048）——砍 FFN 没有改善过拟合，只是压缩表达空间；
- 过程上前段交错，epoch 210 之后 2× 稳定落后 0.1~0.4 pt。

不是免费削减，而是明确 trade-off：**要最高分保留 4×；要 36% 参数和 20% 时间，接受 0.5 pt 损失。**

## 8.8 CIFAR mean/std 归一化：加速前期，不抬天花板

| 对照 | best | 最后 20 ep 均值 | epoch 20 | epoch 40 |
|---|---|---|---|---|
| exp046 无归一化 | **95.22** | **95.08** | 76.39 | 83.77 |
| exp048 + CIFAR mean/std | 95.20 | 95.06 | **79.18** | **86.58** |

- **终点完全打平**（差 0.02 pt）；**前期 epoch 20~40 领先 2.8 pt**；
- train_acc 曲线全程几乎重合；
- 结论：**BN stem 已解决输入尺度问题，归一化在这个配方下冗余**——它让起点更舒服，没改变终点。

## 9. 怎么读这些数字

- **噪声**：10k 测试集的标准误，p≈0.5 时约 ±0.46 pt，p≈0.92 时约 ±0.27 pt。小于 0.5 pt 的差异不要当真。
- **best-of-N 偏差**：从 N 个 epoch 挑最好会虚高约 +0.5 pt；表里的「best」都有这个偏差，「final」没有。
- **单 seed**：全部只跑了 seed 42；差异不超过 1 pt 的结论需要多 seed 复现。
- **条件依赖**：BN 加入后，宽度、深度、lr、增强的结论都变了。任何「A 比 B 好」都要问「在什么配方下」。

### 下次可以复用的顺序

1. 先修输入/优化条件（归一化、warmup、lr），再谈容量。
2. stem 先给「重叠的 3×3 感受野 + BN」，这比加宽加层都便宜：CCT tokenizer +1.18 pt，参数量几乎不变。
3. 容量优先级：宽度 > 深度（d128~d384、有 BN 时）；宽度到 d384 后收益放缓。
4. 增强是「买训练预算」的手段，不是直接涨点；MixUp/CutMix 不可省，LS 可有可无，末段关 MixUp 无效。
5. epoch 也有尽头：240 → 300 只值 0.62~0.67 pt，之后该换结构或补正则。
6. GQA 在训练阶段是无损的参数削减（−8%），真正的收益在推理 KV cache。
7. FFN 倍率不是免费的：4× → 2× 省 36% 参数和 20% 时间，代价 0.5 pt。
8. 调参有尽头：d256 上 eta_min、warmup 长度都已饱和，lr 5e-4 是当前最后一个有效旋钮。
