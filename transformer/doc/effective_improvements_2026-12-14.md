# 哪些改进真的有效：CIFAR-10 ViT 复盘

> 日期：2026-12-14（2026-12-16 补充 exp030~exp048）
> 对象：`transformer/` 下的 CIFAR-10 分类实验（exp001 ~ exp048）
> 一句话：从 0.6665 到 **0.9522**，靠的是四件事：Conv stem 加 BatchNorm（+7.6）、warmup 回归（+6.1）、强增强加长训练（+3.6）、CCT 风格 tokenizer（+1.2）。加宽加深是锦上添花；切细 patch、复杂化 stem 则是负收益。

---

## 0. 排行榜

| 排名 | 改动 | 最干净的对照 | 增益 | 代价 | 可信度 |
|---|---|---|---|---|---|
| 1 | **Conv stem 后加 BatchNorm2d** | exp022 → exp027（6L d256，其他全同） | **+7.64 pt** | 几乎为零，还快 2 倍 | 极高（两处独立复现） |
| 2 | **warmup 300 步** | exp009 → exp011（40 epoch，其他全同） | **+6.1 pt** | 300 步，约 1.5 epoch | 高（但仅在旧配方下验证） |
| 3 | **训练拉长 60 → 120 epoch** | exp017 → exp018（无增强、小模型） | **+4.6 pt** | 时间翻倍 | 高 |
| 4 | **d_model 128 → 256**（有 BN） | exp026 → exp027 | **+3.76 pt** | 时间约 2 倍 | 高 |
| 5 | **强增强 + 长训练** | exp019（200 ep，无增强）→ exp021（240 ep，全增强） | **+3.61 pt** | +40 epoch | 中（增强与 epoch 混杂） |
| 6 | **深度 6 → 12 层**（d128 + BN） | exp026 → exp025 | +1.54 pt | 时间 4.7 倍 | 高 |
| 7 | **d_model 256 → 384**（有 BN） | exp029 → exp031（300 ep，cosine） | +1.39 pt | 35 → 62 分钟 | 高 |
| 8 | **MixUp/CutMix**（在 RandAugment 之上） | exp022 vs exp023（240 ep） | +1.24 pt | 前 140 epoch 更慢 | 中 |
| 9 | **CCT 风格 tokenizer**（Conv k3s1 → BN → ReLU → MaxPool，256 token） | exp040 → exp043（9L d192，240 ep） | **+1.18 pt** | 时间 3.6 倍 | 高 |
| 10 | **lr 3e-4 → 5e-4 + warmup 1.5 → 10 epoch** | exp032 → exp034（d256，240 ep） | **+0.93 pt** | 更快（20 vs 27 分钟） | 高 |
| 11 | **240 → 300 epoch** | exp027 → exp029 / exp043 → exp044 | +0.62~0.67 pt | +20 分钟 | 中（已进入衰减区） |
| 12 | **label smoothing 0.1**（MixUp 之上） | exp030 → exp032 | +0.15 pt | 免费 | 中（噪声内） |
| 13 | **GQA（n_kv_head=3，n_head=6）** | exp044 → exp045 | +0.04 pt（打平） | 参数 −8.3% | 高 |
| 14 | **SeqPool（可学习加权池化）** | exp045 → exp046 | +0.38 pt | +193 参数 | 中高（1.5σ，但后段窗口稳定） |
| — | **patch 4 → 2**（64 → 256 token） | exp027 → exp028 | **−1.96 pt** | 时间 4.4 倍 | 高（负收益） |
| — | **stem 加 1×1 残差块** | exp035 → exp037 | **−2.25 pt** | +0.5 min | 高（负收益） |
| — | **单层 stride-4 → 两层 stride-2 stem** | exp035 → exp038 | −0.22 pt（打平） | +2 min | 高 |
| — | **去掉 MixUp/CutMix**（保留 LS） | exp032 → exp033 | **−2.02 pt** | 更快 | 高（负收益） |
| — | **末段关 MixUp**（mixup_off_epoch） | exp040 → exp041 / exp042 | −0.30 / −0.02 pt | 无 | 高（无效） |
| — | **eta_min 1e-6 → 1e-5** | exp034 → exp035 | 0.00 pt（打平） | 无 | 高 |
| — | **warmup 10 → 20 epoch** | exp035 → exp036 | −0.09 pt（打平） | 无 | 高 |
| — | **FFN 4× → 2×** | exp046 → exp047 | **−0.48 pt** | 参数 −36%、时间 −20% | 高（明确的 trade-off） |
| — | **CIFAR mean/std 归一化** | exp046 → exp048 | **0.00 pt（打平）** | 无 | 高（收敛更快，终点相同） |

同一张表里，增益不能直接相加：它们来自不同基线，而且互相有条件依赖（见第 9 节）。

---

## 1. BatchNorm stem：最大的一刀

把 `Conv2d(3→D, k=4, s=4)` 的输出先过一层 `BatchNorm2d(D)`，再 flatten 成 token。两处独立复现：

| 对照 | 无 BN | 有 BN | 差 |
|---|---|---|---|
| 6L d128，1.20M（exp021 vs exp026） | 0.8150 | **0.8827** | **+6.77 pt** |
| 6L d256，4.75M（exp022 vs exp027） | 0.8439 | **0.9203** | **+7.64 pt** |

为什么这么有效：

- **Conv stem 的输出尺度不受控**。初始化标准差 0.02、输入像素在 [0,1]，stem 输出的逐通道方差可以差几个数量级。后面的 LayerNorm 只做逐 token 归一化，管不到「通道之间」的尺度差异。
- **BN 按通道、跨位置统计**，正好补上这一块。之后的 6~12 个 Pre-LN 块拿到的是尺度一致的输入。
- 副产品：**训练还更快**。d256 从 13.1 秒/epoch 降到 6.6 秒/epoch；d128 从 3.8 秒降到约 3 秒。BN 不减少 FLOPs，提速来自更稳定的数值范围和编译后的融合。

观察到的早期指纹：exp027 在 epoch 20 就到 0.7602，exp022 同 epoch 只有 0.6025。**起步就不一样**，不是「后期慢慢追上来」。

---

## 2. warmup：+6.1 pt，但只在旧配方下验证过

40 epoch、无 BN、无增强的干净对照：

| | exp009 无 warmup | exp011 warmup 300 |
|---|---|---|
| best test_acc | 0.6665 | **0.7278** |
| train_acc@40 | 0.7379 | **0.8546** |
| epoch 1 test | 0.3210 | 0.2523 |

机制见 [warmup_and_adamw_2026-12-13.md](warmup_and_adamw_2026-12-13.md)：AdamW 每步位移约等于 η，和梯度大小无关；第 1 步的 v 只见过一个 batch，方向可能是噪声。warmup 在统计量校准好之前把步幅压小。

注意边界：**这个 +6.1 pt 是在 40 epoch、无 BN、无增强的旧配方下测的**。当前 240 epoch + BN + 强增强的配方里，warmup 的贡献没有重新测过。理论上长训练 + 强正则会让早期坏盆地的伤害变小，但这不是已验证的事实。

---

## 3. 数据增强：固定预算下很小，长训练下很大

增强包 = RandAugment(2, 9) + MixUp/CutMix（mix_prob 0.5）。

| 对照 | 设置 | 结果 | 差 |
|---|---|---|---|
| exp019 vs exp020 | 同为 160 epoch | 0.7789 vs 0.7856 | +0.67 pt |
| exp022 vs exp023 | 240 ep，全增强 vs 仅 RandAug | 0.8439 vs 0.8315 | +1.24 pt |
| exp019 vs exp021 | 200 ep 无增强 vs 240 ep 全增强 | 0.7789 vs 0.8150 | +3.61 pt |

读法：

- **固定预算下，增强的直接涨点很小**（+0.7~1.2 pt）。
- **它的真正作用是延长可训练窗口**。无增强时 train_acc 到 0.94 就过拟合，200 epoch 后不再涨；有增强后 train_acc 只有 0.63~0.80，240 epoch 还在涨。
- MixUp/CutMix 的曲线会交叉：前 140 epoch 只开 RandAugment 反而更快（epoch 40 领先 4.7 pt），160~180 epoch 打平，之后全增强反超。**短预算别开 MixUp/CutMix，长预算才回本。**

---

## 4. 训练长度：早期最便宜，之后递减

| 阶段 | 模型 | 增益 |
|---|---|---|
| 60 → 120 epoch | 6L d128，无增强 | **+4.63 pt** |
| 120 → 200 epoch | 同上 | +0.87 pt |
| 160 → 240 epoch | 6L d128，全增强 | **+2.94 pt** |
| 240 → 300 epoch | 6L d256 + BN，全增强（exp027 → exp029） | **+0.62 pt** |

- **无增强时，160~200 epoch 就饱和**（train 0.94）。
- **有增强时，预算被拉长**：同样的模型从 160 到 240 epoch 还能拿 +2.94 pt。
- **但拉长也有尽头**：exp029 的后三个周期（241-300）best 分别是 0.9248 / 0.9243 / 0.9265，每周期约 +0.2 pt 且不再单调，曲线已经压平。继续加到 400 epoch 大概率只值 +0.2~0.5 pt，**300 epoch 左右是这个配方训练预算的实际拐点**。
- 所以「增强」和「长训练」是一对组合：单开任何一个，收益都有限；两者都到位后，就该换容量或结构杠杆了。

---

## 5. 宽度 vs 深度

| 方向 | 对照 | 增益 | 时间 |
|---|---|---|---|
| 宽度 d128 → d256 | exp026 → exp027（有 BN） | **+3.76 pt** | 13.4 → 27.1 min |
| 宽度 d128 → d256 | exp021 → exp022（无 BN） | +2.89 pt | 15.1 → 55.1 min |
| 宽度 d256 → d384 | exp029 → exp031（有 BN、300 ep、cosine） | **+1.39 pt** | 34.7 → 62.4 min |
| 深度 6 → 12 层 | exp026 → exp025（d128 + BN） | +1.54 pt | 13.4 → 62.7 min |

两个反直觉的点：

- **加 BN 之后，宽度的收益反而变大**（d128→d256：+2.89 → +3.76）。之前「宽度收益递减」的结论只成立于无 BN 的坏条件下。
- **有 BN 时，宽度比深度划算 10 倍以上**：4.75M 的 6L d256（27 分钟，0.9203）打平并超过 2.39M 的 12L d128（63 分钟，0.8981）。再往上到 d384（10.7M，62 分钟）还能拿 +1.39 pt，宽度斜率在 d256→d384 仍在正区间。

---

## 5.5 lr 与 warmup：最后一个有效的超参

lr 是 d256 上最后一个还能涨点的旋钮：

| 实验 | lr | warmup | best test | 说明 |
|---|---|---|---|---|
| exp032 | 3e-4 | 1.5 epoch | 0.9220 | 旧配方 |
| **exp034** | **5e-4** | **10 epoch** | **0.9313** | **+0.93 pt**，且更快 |
| exp035 | 5e-4 | 10 epoch | 0.9313 | eta_min 1e-5，与 exp034 完全相同 |
| exp036 | 5e-4 | 20 epoch | 0.9304 | 更长 warmup 无收益 |

- **高 lr 需要长 warmup 配套**：exp034 前 10 个 epoch 明显落后（epoch 10 时 0.564 vs 0.680），epoch 40 反超，之后全程领先约 1 pt。
- **10 epoch 是甜点**：20 epoch 把有效学习时间挤掉 10 个 epoch，终点没有补偿。
- **eta_min 已经不重要**：1e-6 与 1e-5（峰值的 2%）best 完全相同——说明最后 40 个 epoch 对最终精度贡献很小。
- 这和 CCT 的配方一致（lr 5.5e-4、warmup 10 epoch、cosine），说明在这个模型规模下，**优化器的「跑满」比精细调度更重要**。

---

## 6. 无效或负面的改动

| 改动 | 结论 |
|---|---|
| **patch 4 → 2** | **−1.96 pt，还慢 4.4 倍**（0.9203 → 0.9007，27 → 116 分钟）。train_acc 几乎不变，说明多出的 192 个 token 没带来信息。 |
| **stem 加 1×1 残差块** | **−2.25 pt**（exp035 0.9313 → exp037 0.9088），而两者 train_acc 终点几乎相同（0.8331 vs 0.8299）。多出的 stem 参数没带来容量，只改了优化路径。 |
| **单层 stride-4 → 两层 stride-2 stem** | **打平**（0.9313 → 0.9291，差 0.22 pt ≈ 0.7σ），每 epoch 慢 0.6 秒。中间 16×16 分辨率没有额外价值。 |
| **去掉 MixUp/CutMix（保留 LS 0.1）** | **−2.02 pt**（exp032 0.9220 → exp033 0.9018），train_acc 冲到 0.9731。label smoothing 的软目标强度远不足以替代图像级混合。 |
| **eta_min 1e-6 → 1e-5** | 完全打平（exp034 vs exp035，best 都是 0.9313），最后 20 epoch 均值差 0.04 pt。 |
| **warmup 10 → 20 epoch** | 打平、略负（0.9313 → 0.9304）。20 epoch warmup 挤掉 10 个有效学习 epoch，没有补偿。 |
| **warm restart vs 单周期 cosine** | 240 epoch 下两者打平（0.9203 vs 0.9205，差 0.02 pt）。单周期一路平滑爬升；warm restart 每次掉 4~5 pt 再爬回。**终点一样，过程不同**——重启只在需要中途 checkpoint 集成（snapshot ensemble）时才有额外价值。 |
| GELU vs ReLU | 不是杠杆。d384 下 ReLU 好 1.05 pt，d256 下 GELU 正常；差异随宽度翻转。 |
| warm restart（短预算） | 40 epoch 下无收益，中段还更差（exp004 vs exp005）。只在 100+ epoch 的长训练里作为「能继续训」的手段。 |
| 普通 cosine → warm restart | 长训练下也没有独立增益；exp012（120 ep）实际被更简单的配方超过。 |
| warm restart → 单周期 cosine（240 ep） | 打平（0.9203 vs 0.9205）。重启不是涨点手段，只是「能继续训」的一种安排。 |
| flash attention | 精度与 naive 等价（0.93σ），只买速度（2.1×）和显存（省 1.8 GB）。 |
| gradient checkpointing | 数学精确等价，只买显存。 |

---

## 7. 加速项（不涨点，但让实验做得起）

| 项 | 收益 |
|---|---|
| flash attention（SDPA） | 2.1× 快，省 1.8 GB |
| gradient checkpointing | 显存 4.7 GB → 1.38 GB，精度不变 |
| BatchNorm stem | 附带约 2× 加速（d256） |
| torch.compile + bf16 autocast | 吞吐约 +50% |

没有这些，240 epoch × 十几次消融跑不完。

---

## 8. 当前最佳配方

**总冠军是 exp046：9L d192 + CCT tokenizer + GQA(3 KV head) + SeqPool + 300 epoch，0.9522，3.68M 参数，97.5 分钟。**
同配方的 mean pool 版 exp045 是 0.9484、MHA 版 exp044 是 0.9480——SeqPool 补了 +0.38 pt，GQA 白省 8.3% 参数。

```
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

**性价比版本（19.8 分钟）是 exp035：6L d256 + 单层 Conv+BN stem，0.9313。**
它的结构是 `Conv2d(3→256, k=4, s=4) + BN`、64 token、6 层 d256、MHA、240 epoch。总用时只有 exp046 的 1/5，精度低 2.1 pt。

**另外三条可参考的中间点**：
- exp045：CCT stem + GQA + mean pool，300 ep（94 分钟，0.9484）——SeqPool 之前的版本；
- exp043：CCT stem，240 epoch（76 分钟，0.9413）——如果不想跑 300 epoch；
- exp031：6L d384 默认 stem，300 epoch（62 分钟，0.9404）——纯宽度路线的最好成绩。

复现：

```bash
# 总冠军（98 分钟）
python train.py --model-config cfg/exp046-model.json \
                --train-config cfg/exp046-train.json
# 性价比版（20 分钟）
python train.py --model-config cfg/exp035-model.json \
                --train-config cfg/exp035-train.json
```

---

## 8.5 stem 消融：不是越复杂越好，而是「局部特征 + 归一化」最好

早期（exp035 之后）做过一组 stem 结构对照，当时的结论是「加复杂度不划算」；后来 CCT tokenizer 推翻了一半：

| 实验 | stem 结构 | best test | train@end | 结论 |
|---|---|---|---|---|
| exp035 | 单层 `Conv(k=4, s=4) + BN`（64 token） | 0.9313 | 0.8331 | 基线 |
| exp038 | 两层 stride-2（3→128→256）+ BN（64 token） | 0.9291 | 0.8422 | 打平（−0.22 pt） |
| exp037 | stride-4 → 1×1 残差块 → 1×1 投影（64 token） | 0.9088 | 0.8299 | **−2.25 pt** |
| **exp040** | 同 exp035 的 stem（9L d192 版，64 token） | 0.9295 | 0.8266 | 与 exp035 打平 |
| **exp043** | **CCT tokenizer：Conv(k3,s1)+BN+ReLU+MaxPool（256 token）** | **0.9413** | 0.8531 | **+1.18 pt** |

矛盾吗？不矛盾，关键差异在**卷积感受野**：

- exp038 的两层 stride-2 卷积，每层只看 2×2，**没有重叠、没有 3×3 的局部感受野**——它和单层 stride-4 一样是「硬切 patch」，只是切了两刀；
- exp043 的 CCT stem 用 **3×3 stride-1 卷积保持 32×32 分辨率**，每个输出看到了周围像素，然后用 maxpool 下采样。这才是真正的「局部特征提取」，也是 CCT 论文强调的 inductive bias；
- exp037 的 1×1 残差块在 8×8 特征图上作用太小，纯属扰动。

所以正确的结论是：**stem 的收益来自「重叠的局部感受野 + BN」，不是来自 token 数或深度**。exp028（patch2、256 token、单层 stride-2 硬切）掉 1.96 pt，正好从反面印证：token 多但没有局部感受野，是亏的。

---

## 8.6 GQA 与 SeqPool：CCT 架构的两块拼图

**GQA（exp044 → exp045）**：MHA 6 KV head → GQA 3 KV head，best 0.9480 → 0.9484，最后 20 epoch 均值 0.9462 → 0.9463，参数 4.01M → 3.68M（−8.3%），训练速度几乎不变（19.0 → 18.8 秒/epoch）。训练阶段是白拿的参数削减，真正收益在推理时的 KV cache 减半。

**SeqPool（exp045 → exp046）**：mean pool → `Linear(192→1)` 打分 + softmax + 加权求和。

| 对照 | best | 最后 20 ep 均值 | test loss | 参数 |
|---|---|---|---|---|
| exp045 mean pool | 0.9484 | 0.9463 | 0.2625 | 3,678,346 |
| **exp046 SeqPool** | **0.9522** | **0.9508** | **0.2563** | 3,678,539（+193） |

- **+0.38 pt best / +0.45 pt 均值**，约 1.5σ——方向可信，但不算强显著；
- 后段每个 20-epoch 窗口都稳定高出 0.34~0.41 pt，不是单点噪声；
- 代价是一个 193 参数的线性层，训练多 4 分钟。

机制：mean pool 把 256 个 token 等权平均，SeqPool 让模型自己学「哪些 patch 重要」。和 CCT 原论文用 SeqPool 替代 [CLS] 的设计一致；我们原本没有 [CLS]，用 mean pool 也是等权假设，所以这里是补上了这一块。

---

## 8.7 FFN 倍率：CCT 用 2×，但我们需要 4×

CCT-7/3×1 原版用 `mlp_ratio=2`（FFN 隐藏维 = 2 × d_model），我们一直用 4×。exp047 把 FFN 砍到 2× 做了检验：

| 对照 | best | 最后 20 ep 均值 | test loss | 参数 | 时间 |
|---|---|---|---|---|---|
| **exp046 FFN 4×** | **0.9522** | **0.9508** | **0.2563** | 3.68M | 97.5 min |
| exp047 FFN 2× | 0.9474 | 0.9458 | 0.2638 | **2.35M**（−36%） | **78.5 min**（−20%） |

- **代价 0.48~0.50 pt**（约 2σ），方向明确：FFN 4× 的额外容量是真有用的；
- **train_acc 终点几乎重合**（0.8012 vs 0.8048）——砍 FFN 没有改善过拟合，只是压缩了表达空间；
- 过程上前段交错（epoch 20 时 2× 领先 2.5 pt，epoch 60~100 又落后 1.5 pt），epoch 210 之后 2× 稳定落后 0.1~0.4 pt。

所以这不是「免费的参数削减」，而是一个明确的 trade-off：**要最高分保留 4×；要 36% 参数和 20% 时间，接受 0.5 pt 损失。** 这也解释了为什么 CCT 用 2× 也能到 96.5%——它把省下的参数花在了别处（14 层深度、784 token 的更大变体），我们的 9 层 256 token 配 4× 是等价的容量分配。

---

## 8.8 CIFAR mean/std 归一化：加速前期，不抬天花板

CCT 配方用 CIFAR mean/std 归一化输入，而我们的管线是 `read_image / 255` 直接进 Conv stem。exp048 补上了这一项：

| 对照 | best | 最后 20 ep 均值 | epoch 20 | epoch 40 | test loss |
|---|---|---|---|---|---|
| exp046 无归一化 | **0.9522** | **0.9508** | 0.7639 | 0.8377 | 0.2563 |
| exp048 + CIFAR mean/std | 0.9520 | 0.9506 | **0.7918** | **0.8658** | 0.2589 |

- **终点完全打平**（best 差 0.02 pt，最后 20 epoch 均值差 0.02 pt）；
- **前期明显更快**：epoch 20~40 领先 2.8 pt，epoch 80 仍领先 1.9 pt，之后差距逐渐收敛到 0；
- train_acc 曲线全程几乎重合。

**结论：BN stem 已经把输入的尺度问题解决了，CIFAR 归一化在这个配方下是冗余的。** 它只让优化起点更舒服（动量和方差的初始估计更准），没有改变最终能到达的位置。如果你要复用配方且已经用了 BN stem，可以省略归一化；如果用的是无 BN 的 stem（或者别的数据），归一化的价值可能会大得多。

---

## 9. 怎么读这些数字

- **噪声**：10k 测试集的标准误，在 p≈0.5 时约 ±0.46 pt，在 p≈0.92 时约 ±0.27 pt。小于 0.5 pt 的差异不要当真。
- **best-of-N 偏差**：从 N 个 epoch 里挑最好，会虚高约 +0.5 pt。表里的「best」都有这个偏差，「final」没有。
- **单 seed**：所有实验都只跑了 seed 42。1 pt 以内的结论需要多 seed 复现。
- **消融有条件依赖**：BN 加了之后，宽度、深度、lr、增强的结论都变了。任何「A 比 B 好」的结论，都要问一句「在什么配方下」。

### 下次可以复用的顺序

1. 先修输入/优化条件（归一化、warmup、lr），再谈容量。
2. stem 先给「重叠的 3×3 感受野 + BN」，这比加宽加层都便宜：CCT tokenizer +1.18 pt，参数量几乎不变。
3. 池化别用等权平均：SeqPool 只多 193 个参数，值 +0.38 pt。
4. 容量优先级：宽度 > 深度（d128~d384 区间、有 BN 时）；宽度到 d384 后收益放缓。
5. 增强是「买训练预算」的手段，不是直接涨点；MixUp/CutMix 不可省，LS 可有可无，末段关 MixUp 无效。
6. epoch 有尽头：240 → 300 只值 0.62~0.67 pt；之后该换结构或补正则（Random Erasing / DropPath），而不是继续加预算。
7. GQA 在训练阶段是无损的参数削减（−8%），真正的收益在推理 KV cache。
8. FFN 倍率不是免费的：4× → 2× 省 36% 参数和 20% 时间，代价 0.5 pt；要冲最高分就保留 4×。
9. 调参有尽头：d256 上 eta_min、warmup 长度都已饱和，lr 5e-4 是当前最后一个有效旋钮。
