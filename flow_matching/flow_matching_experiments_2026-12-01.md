# Flow Matching 现状报告（MAE VAE + Transformer + CFG 轮）

更新日期：2026-12-04（3-channel Flow 轮 11-29～11-30；配对对照 11-30～12-01；
2×2 因子实验 12-02；AdaLN 消融 12-03～12-04）  
数据：CIFAR-10，32×32 RGB，训练集 50,000 张，测试集 10,000 张  
设备：NVIDIA GeForce RTX 5080 Laptop GPU  
上游：本报告接续 [experiment_report_2026-11-26.md](./experiment_report_2026-11-26.md)；
11-26～11-27 是 Flow 轮，11-28 是 CFG / velocity floor / 瓶颈分析，11-29～11-30 是
3-channel VAE 与 3-channel Flow 的对照（含 image-space FID），12-01 补做了
**ch3 vs ch4 配对对照**与 **d_model 128 vs 256 三路对比**，12-02 补齐 **2×2 因子实验**，
12-03～12-04 做了 **AdaLN vs token 注入的条件消融**。

> 本文件接替 `flow_matching_experiments_2026-11-28.md`；11-28 及更早的内容一字未改，
> 只在其后追加「3-channel Flow」「配对对照实验」「三路对比」「2×2 因子实验」
> 「AdaLN 消融」五章，并更新结论先行与下一步。

---

## 结论先行

> **⚠️ 12-01 重要修正（两步）。** 11-30 的结论是「3-channel 路线赢了 46%」。
>
> **第一步（配对实验，只差 channel 数）** 推翻了这个归因：同等配置下 **4-channel 反而在
> image FID 上稳定好约 5%**。那 46% 的主体来自 **d_model（128→256）和训练预算
> （35k→125k step）**，不是 channel 数。详见「配对对照实验」一节。
>
> **第二步（三路对比，同一 VAE 下 d128 vs d256）** 把「主体来自 d_model」量化了：
> **d256 在四个 $w$ 上全部赢 d128 约 17–19%**，而 channel 数的净效应只有 5%。
> **d_model 的杠杆约为 channel 数的 3.4 倍**，而且是同一 VAE 下的净效应、没有 decoder
> 混杂。详见「三路对比」一节。
>
> **第三步（2×2 因子实验，12-02）** 补上最后一个角（ch4 d256），发现**负交互**：
> **channel 的 5% 收益在 d256 下塌到 1%**，反向也成立（d_model 在 ch4 下从 19% 降到 14%）。
> 两者是**替代品**：容量够时，多出来的 channel 不再有用。详见「2×2 因子实验」一节。
> **最终排序：d_model（−14~−19%）> CFG（≥−16%，未干净隔离）> channel（−5%→−1%）。**
>
> **第四步（AdaLN 消融，12-04）** 条件注入方式的对照：时间+类别全部保留、CFG 可用，
> 只把「每层 AdaLN 调制」换成「每层把条件加到 token」（省 32.6% 参数）。
> 两个指标都在 **$w\approx1.5$ 处翻转**：$w\le1.25$ token 注入略好（FID −0.7~−2.1%），
> $w\ge1.5$ AdaLN 更好（FID +0.6~+2.3%）。**训练稳定性 AdaLN 明显更优**——5 次 lr 重启
> 全部免疫，而 token 注入每次都爆（最大 385×）。**结论：不替换 AdaLN。**

**（11-30 原判断，已被配对实验修正）3-channel 路线赢了，而且赢得比预期干脆：
换成 3-channel VAE 并加足训练预算后，image FID 从 6.00 降到 3.26（−46%），
离 VAE 天花板只差 0.61。**

> 这里有个必须说清的边界：这个 46% 混合了 channel 数（4→3）、参数量（d128→d256）、
> 训练步数（35k→125k）和 EMA 四项改动。**可以严格归因的是 decoder 上限相同
> （2.65 vs 2.53）和「相对线性地板领先更大」（10.8% vs 6.4%）；46% 本身要等一个
> 对齐配置的 4-channel 对照才能定论。** 详见「跨 VAE 对比」一节。

**（12-01 修正后的结论）** 配对实验给出了答案：

| 指标 | ch3 | ch4 | 赢家 |
|---|---:|---:|---|
| train loss / test velocity | **更低** | 更高 | ch3 |
| image FID（四个 $w$ 全档） | 5.16 / 4.69 / 4.34 / 3.93 | **4.88 / 4.43 / 4.09 / 3.76** | **ch4** |
| VAE decoder ceiling | 2.650 | **2.531** | ch4 |

**velocity loss 和 image FID 再次指向相反的赢家**——这是本项目第三次出现这个现象
（前两次：EMA、latent Fréchet vs image FID）。**选 checkpoint 和评估生成质量必须用
image FID，不能用 velocity loss。**

四轮实验合起来是一句话：**VAE 已经到位，velocity loss 已经贴着地板，CFG 不是主瓶颈，
真正的杠杆是模型容量和训练预算。** 把 d_model 加到 256、训练步数加到 125k，同样的
CFG + EMA 配方直接跨过了「能看出物体」的临界点——而 pairing 实验证明，这跟 3 还是 4
个 channel 关系不大。

按时间顺序的关键发现：

1. **（11-28）velocity MSE 的地板。** 目标 $x_1$ 是 VAE posterior sample，自带不可消除的
   噪声。实测平均：常数预测 1.974，**最优线性预测器 1.399**，当时模型 1.310——只赢 6%。
   逐 channel 看更直接：4-channel VAE 的第 2 个 channel SNR 只有 0.0011，模型在它上面的
   loss（1.5376）和线性地板（1.5339）几乎一样，**什么都没学到**，却吃掉总 loss 的 29%。
2. **（11-28）CFG 是「类别典型性旋钮」，不是瓶颈。** $w$ 从 0 扫到 4，分离度 +180%，
   但 latent Fréchet 谷底仍在 $w=1$，最好只比 baseline 好 3%。
3. **（11-28）EMA 是最便宜的单项收益。** latent Fréchet 44.41 → **42.62**（−4.0%），
   而 velocity MSE 反而略差——「loss 指标看不出生成质量」的直接实证。
4. **（11-29）3-channel VAE 没有死通道。** 最低 SNR 从 0.0011 升到 **1.31**，重建 MSE
   只升 5–7%，SSIM 掉 0.0014，肉眼几乎看不出差别。
5. **（11-29～11-30）3-channel Flow 在混杂对比下大幅领先。** 320 epoch、d256、
   CFG(10% dropout) + EMA。**注意：下表是不同配置之间的比较，不是控制变量实验。**
   12-01 的配对实验（见第 6 条）证明这个领先主要来自容量和预算：

| run | 关键改动 | test velocity（同口径） | image FID ↓ | 距 VAE 天花板 |
|---|---|---:|---:|---:|
| 4-channel EMA run（$w=1$，无 CFG） | d128, 160 ep, batch 256 | 1.3294（EMA） | 6.46 | +155% |
| 4-channel CFG run（$w=1.25$） | d128, 200 ep, batch **512** | 1.3099 | 6.00 | +137% |
| 4-channel CFG run（$w=2.0$） | d128, 200 ep, batch **512** | — | 5.42 | +114% |
| **3-channel d256（$w=1.0$）** | 320 ep, batch 128, CFG+EMA | — | 4.16 | +57% |
| **3-channel d256（$w=1.25$）** | 320 ep, batch 128, CFG+EMA | — | **3.79** | +43% |
| **3-channel d256（$w=1.5$）** | 320 ep, batch 128, CFG+EMA | — | **3.52** | +33% |
| **3-channel d256（$w=2.0$）** | 320 ep, batch 128, CFG+EMA | — | **3.26** | +23% |
| **3-channel d256（raw 权重，测 velocity）** | 320 ep, batch 128, CFG+EMA | **1.2153** | — | — |
| —— 参照：VAE 天花板 | VAE 3-ch posterior 直接解码 | — | **2.65** | 0 |
| —— 参照：VAE 天花板 | VAE 4-ch posterior 直接解码 | — | 2.53 | — |

> 注意：4-channel 的两组数字来自**两个不同的 run**（EMA 那个没有 CFG，CFG 那个没有 EMA），
> 且配置与 3-channel 并未对齐（d128 vs d256、160/200 ep vs 320 ep、batch 256/512 vs 128）。
> 详见「跨 VAE 对比」一节的分解。**46% 是整套配方的效果，不是死通道的净效应。**

> velocity 一列是 `analyze_velocity_floor.py` 在 21 个 $t$ 点、全部 test images 上的同口径
> 估计。3-channel 的 test velocity 是 **1.2153**，线性地板 1.3622——领先 **10.8%**，
> 比 4-channel 的 6.4% 大一截。**低 loss 不是分母变小的假象。**

6. **（12-01）配对实验推翻归因。** 两个只差 channel 数的 run（d128 / 320 ep / batch 128 /
   lr 1e-3 / CFG 10% / EMA 0.9999 / AdaLN 全同）：

| 指标 | ch3 | ch4 | 赢家 |
|---|---:|---:|---|
| best train loss | **1.2342** | 1.3105 | ch3 |
| test velocity / 相对地板领先 | **1.2226 / 10.25%** | 1.2964 / 7.30% | ch3 |
| **image FID**（$w$=1 / 1.25 / 1.5 / 2） | 5.16 / 4.69 / 4.34 / 3.93 | **4.88 / 4.43 / 4.09 / 3.76** | **ch4（全档领先 4.5–5.7%）** |
| VAE decoder ceiling | 2.650 | **2.531** | ch4 |

   **结论：channel 数单独的效果是 ch4 略好约 5%；那 46% 的主体来自 d_model 和训练预算。**
   死通道确实存在（ch4 的 channel 2 领先线性地板 −0.33%），但它**不有害**。

**最实质的结论（12-01 修正版）：** 真正把 Flow 推过「能看出物体」临界点的是**模型容量
（d128→d256）和训练预算（35k→125k step）**，不是去死通道。3-channel 的 velocity loss
更低，但 image FID 更差——又一次证明 loss 和感知质量可以背离。CFG 的 image FID 随 $w$
单调改善，与 latent Fréchet 的「$w=1.25$ 见底」形成鲜明分歧——**latent 空间的 Fréchet
距离不是感知质量的可靠 proxy**。

**诚实边界（已由 12-01 配对实验解答）：** 上面「3-channel 比 4-channel 好 46%」这个数字
把 channel 数、参数量、训练步数、EMA 四件事混在一起。12-01 的对齐实验（第 6 条）已经
把 channel 这一项拆出来：**channel 数单独的效果是 ch4 好约 5%，方向与 46% 相反**。
剩余部分归给容量和预算。这一节的 11-30 表述保留原文，作为「为什么必须做配对实验」的
案例。

---

## 本轮统一设置

> 本节描述的是 **11-26～11-27 那四个 4-channel run** 的底座（d128/d512、h4/h8、EMA）。
> 11-28 的 CFG 续训和 11-29～11-30 的 3-channel run 各有自己的配置，见各自章节的配置表。
> 特别地，**11-28 的 CFG 续训实际用了 batch 512**（目录名 `bs256` 与实际不符）。

四个配置共享同一套底座，只变宽度/头数/EMA：

```text
VAE checkpoint = outputs_vae_latent4_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt
VAE latent      = [B, 4, 16, 16]     →  Flow tokens = [B, 256, 4]
Flow target     = posterior sample   （不是 posterior mean）
input adapter   = Conv2d(4 -> d_model, k=3, p=1)
output adapter  = Conv2d(d_model -> 4, k=3, p=1)
position embed  = 2D sinusoidal
conditioning    = AdaLN-Zero（label one-hot 经 condition_mlp 得到全局向量）
batch size      = 256
epochs          = 160
learning rate   = 2e-4
scheduler       = CosineAnnealingWarmRestarts, T_0 = 40, T_mult = 1
latent norm     = False（直接用 posterior sample 的原始坐标）
decoder-aware   = False（本轮 velocity-only）
sampling        = 50-step Euler
```

训练目标是对 velocity 的 MSE：

$$
\mathcal L
=
\mathbb E_{\,t\sim\mathcal U[0,1),\; x_0\sim\mathcal N(0,I),\; x_1\sim p_{\text{data}}}
\Big[\left\| v_\theta(x_t,t,y) - (x_1 - x_0) \right\|^2\Big],
\qquad
x_t = (1-t)\,x_0 + t\,x_1.
$$

符号表：

| 符号 | 含义 | 形状 / 取值 |
|---|---|---|
| $x_0$ | 源点，标准 Gaussian 噪声 | $[B,256,4]$ |
| $x_1$ | 目标点，VAE encoder 的 posterior sample | $[B,256,4]$ |
| $t$ | 连续时间，每 batch 随机采 | $[0,1)$ |
| $x_t$ | 线性插值路径上的中间点 | $[B,256,4]$ |
| $v_\theta$ | 网络预测的速度场 | $[B,256,4]$ |
| $y$ | 类别 one-hot 条件 | $[B,10]$ |

生成时沿学到的速度场解 ODE，用 Euler 离散化：

$$
\frac{dx_t}{dt} = v_\theta(x_t, t, y),
\qquad
x_0 \sim \mathcal N(0, I),
\qquad
x_{t_{k+1}} = x_{t_k} + v_\theta(x_{t_k}, t_k, y)\,\Delta t.
$$

---

## 结果总表

四个 run 的目录、日志和可复现指标：

| run | 输出目录 | best loss | test velocity MSE | 完成度 |
|---|---|---|---:|---|
| d512/h8/l12 | `outputs_flow_transformer_mae_latent4_ds2_conv2d_d512_h8_l12_sampled_bs256_e160/` | 1.302878（ep 159） | 1.309520 | 完整诊断 ✓ |
| d128/h8/l12 | `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_sampled_bs256_e160/` | 1.326609（ep 153） | 1.328673 | 有 velocity ✓ |
| d128/h8/l12+EMA | `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_sampled_ema9999_bs256_e160/` | 1.326609（raw） | EMA 1.329392 | 有 velocity ✓，缺视觉 |
| d128/h4/l12 | `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h4_l12_sampled_bs256_e160/` | 1.326938（ep 154） | 未评估 | 缺 test + 视觉 |

> 关于速度：d128/h8 与 EMA run 在同一张卡上重叠运行过，d512 也在相近时间窗口里跑过尾巴，
> 所以日志里的每 epoch 秒数不能当作干净的性能对比。参数规模才是这里的主要差异。

---

## 三个关键发现

### 1. 宽度：d128 → d512 是 1.5% 的 velocity 换 16× 参数

$$
\frac{1.328673 - 1.309520}{1.328673} \approx 1.44\%.
$$

d512 的 test velocity MSE 只比 d128 好约 1.5%，但参数从 3.66M 涨到 58.07M。这个收益
单独看不大，但 d512 的**视觉质量**发生了质变：从早期「随机色块 / 无明确对象」跳到「飞机、
汽车、船、卡车常能认出轮廓」。所以宽度带来的不只是 velocity 数字，更是把模型推过了某个
「能形成物体」的临界点。

反过来说：继续堆到 d1024 大概率不会再有这种质变，只会进入边际递减。当时判断「更该解决
目标函数和条件注入方式」；11-28 的 CFG 实验检验了后半句——条件注入确实有收益（$w=1.25$
时分离度 +23%），但不足以改变 FID 的量级，所以「容量/训练预算」这条线仍然成立。

### 2. head 数：h4 与 h8 打平

| 配置 | best loss |
|---|---:|
| d128 / h4 / l12 | 1.326938 |
| d128 / h8 / l12 | 1.326609 |

两者相差 0.025%，属于噪声级别。在 `d_model=128` 这个宽度下，把 128 维切成 4 个 head
还是 8 个 head 不影响表达能力。head 数不是当前自由度。

### 3. EMA(0.9999)：对 velocity MSE 没有帮助（符合预期）

| 指标 | raw | EMA |
|---|---:|---:|
| test velocity MSE | 1.328673 | 1.329392 |

EMA 的 test velocity 反而略高一点点，这是标准的 weight averaging 行为：EMA 牺牲一点
train-loss 口径下的 raw 精度，换取更平滑的采样轨迹和更稳的样本。**velocity MSE 这个指标
看不到 EMA 的价值**。11-28 用同一评估协议补做了分布层面的对照：

| 指标 | raw | EMA |
|---|---:|---:|
| latent Fréchet ↓ | 44.41 | **42.62** |
| marginal std ratio | 0.9384 | **0.9542** |
| inter/intra（image） | 0.3100 | 0.2953 |

EMA 把分布距离降低了 4.0%，把欠散的方差拉得更接近 1，代价只是 class separation 略降
（0.310→0.295）。结论：**EMA 是目前单项收益最便宜的改动，而 velocity MSE 完全看不出它
的价值。**

---

## 为什么 velocity loss 卡住、样本还是糊

这是本轮最核心的机制判断。velocity MSE 的最优解是**条件期望**：

$$
v^\star(x_t, t)
=
\mathbb E\left[ x_1 - x_0 \;\middle|\; x_t, t \right].
$$

当同一个 $x_t$ 能对应多种合理的「下一步细节」时，MSE 会让网络输出这些可能性的**平均**。
平均掉的结果就是一条平滑、居中的速度场，采样出来的 latent 也相应平滑、居中。这正好解释了
d512 诊断里的现象：

- 生成 latent 的边际 std 只比真实小 4.1%（`std ratio = 0.9587`），已经很接近；
- 只有 0.30% 的元素落在真实 3σ 之外，没有尾部爆炸；
- 但**局部结构、部件关系、高频纹理**这些靠 joint/spatial 结构表达的东西仍然错。

换句话说：**marginal 统计对了，joint 结构没对。** velocity MSE 能逼出正确的均值、方差和
大致范围，却逼不出「翅膀该长在哪、腿该有几条」这种多元素联合关系——因为联合关系被条件
平均抹平了。

还有两个次要但真实的原因：

1. **仍有一点欠拟合。** 四个 run 的 best loss 都在最后 6 个 epoch 里继续刷新，d512 的
   best 落在 epoch 159。loss 还没完全躺平，只是下降得越来越慢。
2. **VAE 还有 1 个近先验 channel。** MAE VAE 有 3 个强有效 channel，第 4 个信号弱。Flow
   仍要为一个几乎无信息的维度分配容量。

---

## d512 的 latent 分布诊断（唯一做过完整诊断的 run）

每类 512 张真实图 + 512 个生成 latent，共 5,120 对，全部在完整 $16\times16$ grid 上统计：

| 指标 | 值 | 解读 |
|---|---:|---|
| channel mean absolute error | 0.02283 | 均值位置几乎对齐 |
| generated / real std ratio | **0.95866** | 边际方差只小 4.1%，远好于旧实验的 under-dispersion |
| outside real 3σ | **0.00299** | 无整体尾部爆炸 |
| real round-trip RMSE | 0.57955 | VAE 自身 encode→decode→encode 的固有误差 |
| generated round-trip RMSE | **0.56807** | 生成 latent 甚至更「圆滑」，但没被 decoder 推到陌生区域 |

`generated round-trip < real round-trip` 这个细节很有信息量：它说明生成 latent 落在了一个
比真实 posterior 更平滑、更居中的区域里，decoder 仍然能解码，但那个区域里天然缺少真实
posterior 才有的尖锐 joint 结构。这再次指向「条件平均抹平细节」，而不是「采样路径错了」或
「decoder 接口错了」。

---

## 采样步数不是瓶颈

d512 上把 50-step Euler 加到 100-step，用完全相同的初始噪声：

| 指标 | 50 vs 100 steps |
|---|---:|
| image MSE | 0.0000600 |
| image MAE | 0.00573 |
| image SSIM | **0.99836** |

两组图几乎一样。也就是说 **integration error 已经可以忽略**，继续加采样步数解决不了主体
模糊和局部结构问题。问题在速度场本身，不在 ODE 离散化。

---

## 流程总览

```mermaid
flowchart LR
    N["x_0 ~ N(0,I)<br/>256 tokens × 4 ch"] --> IN["Conv2d input adapter<br/>4 -> d_model"]
    IN --> PE["+ 2D sinusoidal<br/>position embedding"]
    PE --> BLK["12 × AdaLN-Zero blocks<br/>global class condition"]
    BLK --> OUT["Conv2d output adapter<br/>d_model -> 4"]
    OUT --> V["v_θ(x_t, t, y)<br/>predicted velocity"]
    V --> STEP["Euler step<br/>x_{t+1} = x_t + v·Δt"]
    STEP -->|"loop 50 steps"| BLK
    STEP --> Z["x_1 ≈ posterior sample"]
    Z --> DEC["frozen VAE decoder"]
    DEC --> IMG["32×32 image"]
```

图里要留意的只有一件事：**条件 $y$ 是全局的**。它通过 `condition_mlp` 变成一个向量，用
AdaLN-Zero 调制每个 block 的 scale/shift，因此它决定的是「这是一架飞机」还是「这是一只猫」
这类整体语义，而不是「机翼在左、尾翼在后」这类局部空间关系。局部关系只能靠 position
embedding + attention 自己从数据里学，而 velocity MSE 恰恰会把它平均掉。

---

## Velocity MSE 的地板（11-28 新增）

### 这个 loss 到底能降到多少？

训练目标是一对随机变量：$x_0\sim\mathcal N(0,I)$ 与 $x_1$ = VAE posterior sample。
给定 $x_t=(1-t)x_0+t x_1$，网络最多只能预测条件期望

$$
v^\star(x_t,t)=\mathbb E\left[x_1-x_0\;\middle|\;x_t,t\right].
$$

$x_1$ 里含有 VAE 的采样噪声 $\sigma\odot\epsilon$，而 $\epsilon$ 对网络不可见，所以即使
$v_\theta=v^\star$，loss 也不会是零。这个不可消除的部分有多大？用几个参照点量出来。

### 三个参照点

| 参照 | 定义 | 数值 |
|---|---|---:|
| constant | 永远预测零速度 | 1.9740 |
| linear | 逐 $t$ 的最优线性预测器（用真实 latent 协方差） | **1.3990** |
| model | d128 Flow，CFG 微调后（21 个 $t$ 点平均） | **1.3099** |
| i.i.d. 高斯解析地板 | 独立单位高斯通道的理论值 $\pi/2$ | 1.5708 |

线性预测器怎么算：若 $x_1$ 的经验协方差为 $S$、$x_0\sim\mathcal N(0,I)$，则
$\operatorname{Cov}(x_t,v)=tS-(1-t)I$，$\operatorname{Cov}(x_t)=(1-t)^2I+t^2S$，
最优线性残差为

$$
\mathcal L_{\text{lin}}(t)
=
\frac{\mathbb E\|v\|^2}{D}
-
\frac{\operatorname{tr}\!\left(C^\top \operatorname{Cov}(x_t)^{-1} C\right)}{D},
\qquad C=tS-(1-t)I.
$$

符号表：

| 符号 | 含义 | 形状 / 取值 |
|---|---|---|
| $D$ | latent 总维数，$256\times4$ | 1024 |
| $S$ | 真实 posterior sample 的协方差 | $D\times D$ |
| $C$ | $\operatorname{Cov}(x_t,v)$ | $D\times D$ |
| $\mathbb E\|v\|^2/D$ | 常数预测器的 per-element loss | 标量 |

![velocity floor](outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200/velocity_floor.png)

两条曲线在 $t\to0$ 和 $t\to1$ 分别收敛到约 0.97 和 1.01——那里 $x_t$ 几乎等于 $x_0$ 或
$x_1$，剩下的只有另一端不可见的噪声。中段 $t\approx0.5$ 最贵，因为两端都不确定。模型曲线
**全程低于**线性曲线，中段领先最多（1.518 vs 1.684）。

### 逐 channel：一个纯噪声通道吃掉了 29%

| channel | constant | linear floor | model（pre-CFG） | model（CFG） |
|---|---:|---:|---:|---:|
| 0 | 1.9881 | 1.3375 | 1.1289 | 1.1250 |
| 1 | 1.9680 | 1.4183 | 1.2649 | 1.2618 |
| 2 | 1.9864 | 1.5339 | **1.5377** | **1.5376** |
| 3 | 1.9536 | 1.3747 | 1.3170 | 1.3154 |

channel 2 的 SNR 只有 0.0011（$\mu$ 几乎不随图像变化、$\sigma\approx1$），模型在它上面的
loss 和线性地板几乎完全一样——**它学到的东西为零**，却占了总 loss 的
$1.5376/4/1.3099\approx29.3\%$。channel 0/1/3 上模型分别比线性地板低
15.9% / 11.0% / 4.3%。

### 这条分析改变了什么

- **velocity MSE 不适合做模型选择或调参指标。** 它的分母里塞着 1.0–1.7 的不可消除噪声，
  1% 的差异没有意义。EMA 是最直接的例子：loss 略差、FID 好 4%。
- **「loss 还在降」不能推出「再训练就会明显变好」。** 必须同时看分布指标和视觉。
- **latent 的浪费是实打实的。** 4 个 channel 里 1 个纯噪声，等于 25% 的输出维度和约 29%
  的 loss 预算花在不可学的东西上。下一步应旋转/白化 latent，用 PCA 或 SNR 确定有效 rank，
  再决定是否把 channel 2 彻底去掉。

---

## CFG 实验（11-28 新增）

### 动机

Flow 采样解 ODE $\dot x_t=v_\theta(x_t,t,y)$。如果类别条件只通过 AdaLN 的全局调制注入，
它在每个 spatial token 上的约束可能不够强；采样时就容易落到「各类的平均脸」。CFG 同时算
条件与无条件的速度场，再向外推：

$$
v_{\text{cfg}}(x_t,t,y)
=
v_\theta(x_t,t,\varnothing)
+
w\left(v_\theta(x_t,t,y)-v_\theta(x_t,t,\varnothing)\right).
$$

| 符号 | 含义 |
|---|---|
| $y$ | 类别 one-hot |
| $\varnothing$ | 学出来的 null condition（全零 label → `null_label_embedding`） |
| $w$ | guidance scale；$w=1$ 就是普通条件采样，$w=0$ 是无条件 |

### 实现（`flow_matching.py` / `train_flow_matching.py`）

1. 新增参数 `null_label_embedding`，初始化成「均匀类别混合」的 embedding
   `label_embed(1/K · ones)`，即平均类别的先验。
2. `forward()` 允许 all-zero label 行并映射到 null embedding；其它 one-hot 校验不变。
3. 训练时以 `null_label_prob`（本轮 0.1）把 batch 内一部分 label 置零，让同一个网络同时学
   conditional 与 unconditional 速度场。
4. 采样时 `forward_with_guidance()` 把 conditional / null 拼成一个 batch 前向，再组合成
   $v_{\text{cfg}}$。
5. 旧 checkpoint 兼容：`load_flow_state_dict()` 只容忍缺失 `null_label_embedding`；
   优化器参数数量变化时自动重建 optimizer 并打 warning。
6. 新增 CLI：`--data-dir`、`--null-label-prob`、`--guidance-scale`、`--reset-best-loss`。

新增 9 个单元测试（`tests/test_flow_cfg.py`）：null 与 conditional 不同、$w=0/1$ 边界、
$w$ 的线性外推、非法 label 报错、旧 checkpoint 加载、其它缺参数仍然报错。

### 训练

从 d128/h8/l12 的 epoch-160 checkpoint 续训 40 个 epoch（160→199）：

| 项目 | 值 |
|---|---|
| 参数 | 3,655,172 + 128（null embedding） |
| epochs | 40（累计 200） |
| batch size | **512**（⚠️ 续训时未传 `--batch-size`，沿用了 `TRAIN_BATCH_SIZE=512` 默认值；目录名里的 `bs256` 与实际不符，checkpoint 记录为 512，每 epoch 46 s ≈ 98 steps 可佐证） |
| null_label_prob | 0.1 |
| optimizer | 参数数变化后重建的 AdamW |
| scheduler | 续用 warm restart；epoch 160 正好是新的 40-epoch 周期起点 |
| best train loss | **1.326022**（pre-CFG 1.326609） |
| 耗时 | 约 40 分钟（~46–58 s/epoch） |

两点值得注意：

- 加了 10% 无条件样本后 training loss 没有变差，反而略好。用同一估计器复核，conditional
  velocity 从 1.3121 降到 **1.3099**——CFG 训练没有损害条件场。
- $w=0$ 生成的图像是「通用 CIFAR 场景」（草地、天空、模糊动物），不是噪声，说明 null
  path 确实学到了边缘分布。

### 引导扫描

每档 10,000 个 latent（每类 1,000），50-step Euler，同一初始噪声：

| w | latent Fréchet ↓ | per-class Fréchet | std ratio | outside 3σ | round-trip | inter/intra latent | inter/intra image |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 43.81 | 414.89 | 0.9453 | 0.00261 | 0.56454 | 0.0309 | 0.0276 |
| 1.0 | **43.06** | 375.68 | 0.9473 | 0.00258 | 0.56566 | 0.1365 | 0.3037 |
| 1.25 | 43.08 | **375.46** | 0.9523 | 0.00269 | 0.56675 | 0.1663 | 0.3723 |
| 1.5 | 43.72 | 378.56 | 0.9587 | 0.00282 | 0.56808 | 0.1948 | 0.4366 |
| 2.0 | 47.35 | 392.65 | 0.9751 | 0.00322 | 0.57141 | 0.2474 | 0.5500 |
| 3.0 | 64.53 | 441.85 | 1.0156 | 0.00444 | 0.58041 | 0.3358 | 0.7274 |
| 4.0 | 92.67 | 506.20 | 1.0600 | 0.00621 | 0.59281 | 0.4059 | 0.8554 |

![guidance sweep](outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200/guidance_sweep.png)

同一协议下的对照组：

| run | latent Fréchet ↓ | std ratio | inter/intra image |
|---|---:|---:|---:|
| pre-CFG baseline（$w=1$） | 44.41 | 0.9384 | 0.3100 |
| EMA（$w=1$） | **42.62** | 0.9542 | 0.2953 |

### 怎么读

1. **$w$ 在做它该做的事。** 类别分离度从 0.304 单调升到 0.855；marginal std ratio 从
   0.947 升到 1.06，把 Flow 一直存在的 under-dispersion 修到了 1 附近。有意思的是
   **within-class spread 几乎不变**（image intra-class RMS 稳定在 0.30），所以这里不是
   「用多样性换分离度」，而是把类间距离拉开了。
2. **有一个近乎免费的区间。** $w=1.25\sim1.5$ 时分离度 +23%/+44%，FID 只 +0%/+1.5%，
   round-trip 基本不动（0.566→0.568，仍低于真实 posterior 的 ~0.58）。视觉上类别更清楚、
   对比更强。**这是本轮可以直接采用的推理配置。**
3. **$w\ge2$ 进入过引导区。** 颜色饱和、类内多样性向「原型」塌缩（$w=4$ 时鸟和船几乎
   只剩一种轮廓），round-trip 升到 0.593、3σ 外概率升到 0.0062，说明 latent 已经偏离
   decoder 熟悉的流形。
4. **（4-channel latent 空间内的）FID 谷底仍在 $w=1$。** guidance 并没有让生成 latent 的
   分布更接近真实 posterior；它只是把「类别典型性」和「latent 分布保真度」的 trade-off
   显式摆出来。最好的 FID（43.06）也只比 pre-CFG 好 3%，还不如单纯加 EMA（42.62）。

> ⚠️ **后续发现（11-30）：这一条在 image 空间里不成立。** 用 AlexNet image FID 重测
> 之后，guidance 的 image FID 随 $w$ **单调改善**（3-channel 上 4.16 → 3.26），与这里的
> latent Fréchet 走向相反。**latent Fréchet 不是感知质量的可靠 proxy**，详见
> 「3-channel Flow」一章的「引导扫描」小节。此处保留原文以记录当时的判断。

#### 12-01 补充：CFG 的收益被这次评估低估了

这一节的结论「CFG 只值 3%，不如 EMA」**建立在 latent Fréchet 上**，而 latent Fréchet
后来被证明不是感知质量的可靠 proxy。把同一批 checkpoint 换成 image FID 重测，结论明显不同：

| 指标 | pre-CFG baseline | CFG $w=1.25$ | CFG $w=2.0$ | 最好一档的改善 |
|---|---:|---:|---:|---:|
| latent Fréchet（11-28 用的） | 44.41 | 43.08 | **47.35（更差）** | **−3.0%** |
| **image FID（12-01 补测）** | **6.458** | **6.001** | **5.420** | **−16.1%** |

**同一个 checkpoint、同一个 4-channel VAE，两个指标给出方向相反的结论：**

- latent Fréchet 在 $w=2$ 时**变差**（44.41 → 47.35），所以 11-28 判断「$w\ge2$ 进入
  过引导区」，并在 $w=1.5$ 就停了扫描；
- image FID 在 $w=2$ 时**变好**（6.458 → 5.420）。

原因在于两者惩罚的东西不同：latent Fréchet 把「生成 latent 偏离真实 posterior 分布」
记为错误，而强引导本来就会把 latent 推出真实分布的范围（这正是 round-trip 和 3σ 指标
上升所测到的）——**但被推出分布的那部分，在人眼里反而是更清晰的图像**。image FID 走完整的
VAE 解码，能看见「偏离分布」最终变成了什么，所以它是对的。

**这对「CFG 到底有多大收益」这个问题的影响：**

- 11-28 给出的「3%」应当作废，**改成至少 16%（$w=1\to2$）**；
- 但这 16% **仍然不是 CFG 的净效应**：那个 run 是「从 epoch-160 续训 40 epoch + 训练期
  10% label dropout + 采样期 $w=2$」的复合改动，混了额外训练预算；
- **真正干净的 CFG 对照仍然缺失**——需要在同一个 checkpoint 上比 $w=0$（纯无条件）与
  $w=1$（纯条件），或者训练一个「无 CFG、其余全同」的孪生 run。前者现在就能做（所有
  12-01 的 run 都有 `null_label_prob=0.1`），后者要 6–9 小时一个 run。

> 这是本项目**第二次**遇到「latent 指标与 image 指标给出相反结论」：第一次是 3-channel
> Flow 的引导扫描（latent Fréchet 在 $w=1.25$ 见底，image FID 单调降），第二次就是这里。
> **结论：11-28 及更早所有基于 latent Fréchet 的排序都应当用 image FID 复核。**

### 视觉对照

- 真实 posterior sample 直接解码（VAE 上限）：
  `outputs_flow_cfg_baseline_d128_eval/real_latent_decode_grid.png`——边缘、毛发、纹理都
  清楚，说明模糊不是 decoder 造成的。
- CFG 扫描网格：
  `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200/guidance_grid_w{0,1,1.25,1.5,2,3,4}.png`。

**这一节最重要的一句话：** CFG 是一个有效的「类别典型性旋钮」，但它没有修好 within-class
细节。$w=3$ 时模型仍然画不出猫的具体姿态，只会把「猫」的原型画得更浓。这说明瓶颈不在条件
强度，而在模型对类内 joint structure 的建模能力。

---

## 3-channel VAE（11-29 新增）

### 动机

逐 channel 分析显示 4-channel MAE VAE 的第 2 个 channel 是纯噪声（SNR 0.0011），却占了
Flow 总 loss 的 29%。一个自然的假设是：**VAE 实际只需要 3 个有效维度，多出来的槽位只是
让 encoder 把其中一个闲置了。** 如果直接训练 3-channel VAE，可能在不损失重建的前提下得到
一个「全部通道都有效」的 latent。

### 配置

除 `latent_channels=3` 外，与 4-channel MAE 基线完全一致：

```text
downsample_factor = 2
latent_channels   = 3
hidden_channels   = (32, 64, 64, 64)
reconstruction    = MAE
kl_weight         = 1.25e-5
ssim_weight       = 0.1
lpips_weight      = 0.1
batch_size        = 256
epochs            = 100
parameters        = 393,289（4-channel 为 393,995）
```

训练只用了约 **10 分钟**（约 6 s/epoch），因为数据已经搬到 `data_rw`，不再是 9p 上的
逐文件读取。

### 重建对照（完整 10,000 张 test set，固定 seed 1234）

| 指标 | 3-channel | 4-channel MAE | 相对变化 |
|---|---:|---:|---:|
| mean MSE ↓ | 0.000848 | 0.000789 | +7.5% |
| sample MSE ↓ | 0.001055 | 0.000993 | +6.2% |
| mean SSIM ↑ | 0.9701 | 0.9715 | −0.0014 |
| sample SSIM ↑ | 0.9643 | 0.9657 | −0.0014 |
| mean LPIPS ↓ | 0.003653 | 0.003513 | +4.0% |
| sample LPIPS ↓ | 0.004364 | 0.004173 | +4.6% |
| sample − mean MSE ↓ | 0.0002634 | 0.0002629 | 持平 |
| KL / image | 1115.9 | 1145.6 | −2.6% |

### 关键结果：3 个 channel 全部有效

| channel | 3-channel SNR | 4-channel SNR |
|---:|---:|---:|
| 0 | 1.31 | 86.32 |
| 1 | 18.17 | 14.34 |
| 2 | 14.81 | **0.0011** |
| 3 | — | 1.43 |

3-channel VAE 的最低 SNR 是 **1.31**——**没有死通道**。也就是说，4-channel 模型里那个
SNR 0.0011 的闲置维度，在 3-channel 版本里被真正利用起来了。代价是重建 MSE 上升 5–7%，
SSIM 下降 0.0014，视觉上几乎看不出差别（`best_reconstruction.png` 对照）。

这说明此前的判断成立：**这个 VAE 的信息量本来就只需要约 3 维；4 个槽位里多出的那个不是
容量，而是浪费。** 对 Flow 而言，目标从 $4\times256=1024$ 维降到 $3\times256=768$ 维，
且每一维都携带信号。

### 还没做的

- ~~3-channel 上的 Flow 还没有训练。~~ **已于 11-29～11-30 完成，见下一章。**
- 2-channel 对照没跑。按 SNR 判断，channel 3 在 4-channel 模型里仍有 1.43 的有效信号，
  减到 2 个大概率会损失重建，不建议作为主线。

---

## 3-channel Flow（11-29～11-30 新增）

### 动机：把「死通道」这个假设真正做掉

11-28 的分析指向一个具体嫌疑：4-channel VAE 里有一个 SNR 0.0011 的纯噪声 channel，
模型在它上面学不到东西，却占掉 25% 的输出维度和 29% 的 loss。如果这个通道是「浪费」，
那么换成 3-channel VAE（全部有效 channel）之后，Flow 应该在同等的训练预算下拿到更好的
分布质量和视觉质量，而不只是 loss 数字变小。

这一章就是把这件事做完，并用 **image-space FID** 给出跨 VAE 可比的判据。

### 为什么必须用 image FID

latent Fréchet 只能在同一 VAE 的 latent 空间内比较。3-channel 和 4-channel 的 latent
维度不同（768 vs 1024）、坐标系不同，彼此的 Fréchet 数字**不可比**。所以新增
`eval_image_fid.py`：把生成 latent 解码成 32×32 图像，再用 AlexNet pool5 特征算 FID。
这样两套 VAE 的数字落在同一个图像空间里，可以直接排名。

| 项目 | 值 |
|---|---|
| 生成样本 | 每类 1,000 个，共 10,000 |
| 参照 | 全部 10,000 张真实 test images |
| 特征 | AlexNet pool5，256 维，ImageNet 权重 |
| 采样 | 50-step Euler，同一随机种子 777 |
| 数值口径 | 与文献 Inception FID **不可直接比**，只在同一空间内横向比较 |

同时新增 `eval_vae_ceiling_fid.py`，测「如果 Flow 完美（latent 正好是真实 posterior
sample 解码），这个 VAE 能达到的 image FID 下限」。两个 VAE 的 ceiling 分别是：

| VAE | ceiling image FID |
|---|---:|
| 3-channel | **2.65** |
| 4-channel | **2.53** |

**两个 ceiling 几乎一样。** 这说明 4-channel 的问题从来不是 decoder 不够好，而是 Flow
学不出来。有了这个参照，Flow 的 FID 差距才能拆成「离 decoder 上限还有多远」。

### 训练配置

```text
VAE checkpoint   = outputs_vae_latent3_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt
latent           = [B, 3, 16, 16]   → Flow tokens = [B, 256, 3]
d_model          = 256
n_layer / n_head = 12 / 8
epochs           = 320
batch size       = 128
lr               = 1e-3
scheduler        = CosineAnnealingWarmRestarts, T_0 = 40
EMA decay        = 0.9999
null_label_prob  = 0.1   （CFG 训练）
guidance during training sampling = 1.25
```

训练曲线（`training_curve.png`）是一条干净的下坡：epoch 0 的 1.427 → epoch 319 的 1.2224，
每 40 epoch 的 warm restart 处有可见的小台阶，说明 lr 周期正常工作。best train loss
**1.2224**（epoch 316），全程约 **3.5 小时**，约 68 s/epoch。

> 注意口径：1.2224 是 **training** loss；11-28 那张表的 1.31 是 **test** velocity。
> 两者不能直接比。下面用 `analyze_velocity_floor.py` 给出同口径的 test 数字。

### 同口径 test velocity：不只分母变小

在 21 个 $t$ 点、全部 10,000 张 test images 上重测：

| 指标 | 3-channel d256（320 ep） | 4-channel d128（200 ep） |
|---|---:|---:|
| test velocity MSE（逐 t 平均） | **1.2153** | 1.3099 |
| 最优线性地板 | 1.3622 | 1.3990 |
| 模型相对地板的领先 | **10.8%** | 6.4% |

如果 3-channel 只是「分母里少了一个纯噪声维度」，模型相对线性地板的领先应该保持不变。
实际从 6.4% 升到 **10.8%**——**模型确实学到了更多有效结构**。

逐 channel 看，3 个通道全部有效、全部被模型利用：

| channel | constant | linear floor | model | 模型领先地板 |
|---:|---:|---:|---:|---:|
| 0 | 1.9527 | 1.3688 | 1.3039 | 4.7% |
| 1 | 1.9853 | 1.3452 | 1.1116 | **17.4%** |
| 2 | 1.9628 | 1.4153 | 1.2304 | **13.1%** |

对比 4-channel 的 channel 2：model 1.5376 vs linear 1.5339，领先 0.2%——**没有死通道了**。

### 引导扫描：latent Fréchet 与 image FID 打起来了

每档 10,000 个 latent（每类 1,000），50-step Euler，同一初始噪声：

| $w$ | latent Fréchet | image FID ↓ | std ratio | inter/intra（image） |
|---:|---:|---:|---:|---:|
| 1.0 | 22.63 | 4.16 | 0.9505 | 0.291 |
| 1.25 | **22.57** | 3.79 | 0.9575 | 0.348 |
| 1.5 | 22.86 | 3.52 | 0.9661 | 0.399 |
| 2.0 | 24.65 | **3.26** | 0.9868 | 0.481 |

![latent3 sweep](outputs_comparison_2026-11-30/latent3_sweep.png)

四联图从左到右：latent Fréchet、类间分离度、marginal std ratio、image FID。要留意的是
**第一张和第四张的走向相反**——latent Fréchet 在 $w=1.25$ 见底后上升，image FID 却一路
下降。这是本章最重要的方法学发现：

$$
w_{\text{opt}}^{\text{latent}} \approx 1.25
\neq
w_{\text{opt}}^{\text{image}} \ge 2.0.
$$

**同一次引导扫描，两个指标选出不同的最优 $w$。** 原因是 latent Fréchet 把「偏离真实
posterior 分布」当作惩罚，而 CFG 的 $w>1$ 本来就是在故意往类别原型方向推；这种偏移在
latent 空间里是「失真」，在 AlexNet 特征空间里却更接近真实图像的整体统计。**感知质量
和 latent 分布保真度不是同一件事。**

### 跨 VAE 对比：3-channel 全面胜出

![image fid cross vae](outputs_comparison_2026-11-30/image_fid_cross_vae.png)

> 图中前三根柱是 4-channel 的两个 run（`4ch EMA` 来自 11-27 的 EMA run，`4ch CFG` 来自
> 11-28 的 CFG run；前者无 CFG，后者无 EMA），后四根柱是 3-channel 的同一个 run 在四档
> $w$ 上的结果。柱高只能说明「这套配方最终做到了多少」，**不能把整段差值全记在 channel
> 数头上**——原因见下面的配置表。

#### 每个数字对应哪个试验

三行 4-channel 的参照数字来自**两个不同的 run**，必须分开看：

| 报告中的行 | image FID ↓ | checkpoint 目录 | 权重 | $w$ |
|---|---:|---|---|---:|
| 4-channel EMA | 6.46 | `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_sampled_ema9999_bs256_e160/` | `ema_model` | 1.0 |
| 4-channel CFG | 6.00 | `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200/` | `model` | 1.25 |
| 4-channel CFG | 5.42 | 同上 | `model` | 2.0 |
| **3-channel CFG+EMA** | **4.16 / 3.79 / 3.52 / 3.26** | `outputs_flow_transformer_mae_latent3_ds2_conv2d_d256_h8_l12_cfg10_ema9999_sampled_bs128_e320/` | `ema_model` | 1.0 / 1.25 / 1.5 / 2.0 |

**为什么 EMA 那个数不在 CFG 目录里**：11-28 的 CFG 微调 run 没有同时维护 EMA
（它 checkpoint 里 `ema_model` 是 `None`，`ema_decay=0.0`）。所以「4-channel + EMA」只能用
11-27 单独训的那个 EMA run。这是本对比里最不该被忽略的一个细节——**6.46 和 6.00 来自
两个不同的 4-channel 模型**。

#### 配置并未完全对齐

| 项目 | 4-channel EMA | 4-channel CFG | 3-channel CFG+EMA |
|---|---|---|---|
| latent channels | 4 | 4 | **3** |
| d_model | 128 | 128 | **256** |
| epochs | 160 | 200（160 续训 40） | **320** |
| batch size（实际） | 256 | **512** | **128** |
| CFG 训练（10% dropout） | ❌ | ✅ | ✅ |
| EMA 0.9999 | ✅ | ❌ | ✅ |
| test velocity（同口径） | 1.3294（EMA） | 1.3099（raw） | **1.2153（raw）** |

> ⚠️ **batch size 与目录名不符**：`..._cfg10_sampled_bs256_e160to200/` 目录名写的是
> `bs256`，但续训时没有传 `--batch-size`，实际沿用了 `TRAIN_BATCH_SIZE=512` 的默认值。
> checkpoint 里记录的 `fm_train_config.batch_size` 是 **512**，每 epoch 耗时（46 s，约 98
> steps）也对得上。阅读旧实验时**以 checkpoint 里的配置为准，不要相信目录名**。

#### 因此，46% 的改善不是干净的控制变量结果

$$
\frac{6.00 - 3.26}{6.00} \approx 45.7\%
$$

这个数把「3-channel」和另外三件事**同时**算进去了：

- **参数量** d_model 128 → 256（约 4×）；
- **训练步数** 35k → 125k（约 3.6×）：4-channel 的 EMA run 是 160 ep × 196 step = 31.4k，
  CFG run 累计 160 ep × 196 + 40 ep × 98 = 35.3k；3-channel 是 320 ep × 391 = 125.1k；
- **EMA**：4-channel 两个 run 各只有一个（EMA run 无 CFG、CFG run 无 EMA），
  3-channel 两者都有。

所以准确的说法是：

> **「3-channel + 更大模型 + 更多步数 + CFG + EMA」这一整套配方，比 4-channel 上任何
> 一个单独调过的配置好 46%。**

**可以严格归因的只有两件事**，它们都是同 VAE 内的比较：

1. **两个 VAE 的 decoder 上限几乎相同**（3-ch 2.65 vs 4-ch 2.53）。同架构、同超参、
   同数据，只换 `latent_channels`。这条是干净的。
2. **同口径 test velocity 的「相对地板领先」**：3-channel 10.8% vs 4-channel 6.4%。
   两者都在各自 VAE 的坐标里测，分母含各自的目标噪声，但「相对线性地板赢了多少」
   这个量是跨 VAE 可比的结构性指标。

**不能严格归因的**：3.26 与 6.00 之间的差值里，有多少来自去死通道、多少来自 d_model
128→256、多少来自多出来的 10 万步、多少来自 EMA，目前**没有拆开**。

要干净地拆，需要一个对齐配置的 4-channel 对照：d256 + 320 epoch + batch 128 + CFG +
EMA。这是下一轮最值得跑的一个实验（见「下一步」第 1 条）。

#### 已知的悲观偏置

值得指出：这个混杂**整体上对 4-channel 不利**。4-channel 的两个 run 都更小、更短，
而 4-channel VAE 的 latent 还多一个纯噪声维度要学。所以「3-channel 更好」这个方向
大概率是真的；**46% 这个具体数字偏大，不能当作干净的效应量**。

#### 3-channel 内部是干净的

四档 $w$ 之间只变引导强度，其他全同（同 checkpoint、同 EMA、同噪声、同采样步数），
所以 **4.16 → 3.26 这条单调下降的曲线本身是可靠的**。而且 3.26 距离天花板 2.65 只差
0.61——**Flow 已经吃到了 VAE 潜力的大部分**。剩下的 0.61 是 Flow 自身在 within-class
joint structure 上的残余误差，不是 latent 表示的问题。

### 配对对照实验（11-30 启动，进行中）

为了把「channel 数」从前面那 46% 里单独拆出来，11-30 17:14 启动了一对**只差 channel
数**的 run：

| 项目 | ch=3 孪生体 | ch=4 孪生体 |
|---|---|---|
| 输出目录 | `outputs_paired_ch3_d128_h8_l12_cfg10_ema9999_bs128_e320/` | `outputs_paired_ch4_d128_h8_l12_cfg10_ema9999_bs128_e320/` |
| VAE | `outputs_vae_latent3_...e100/vae_best.pt` | `outputs_vae_latent4_...e100/vae_best.pt` |
| **latent_channels** | **3** | **4** |
| d_model / n_layer / n_head | 128 / 12 / 8 | 128 / 12 / 8 |
| num_tokens | 256 | 256 |
| conditioning | AdaLN-Zero | AdaLN-Zero |
| position / adapters | 2d / conv2d / conv2d | 2d / conv2d / conv2d |
| epochs / batch / lr | 320 / 128 / 1e-3 | 320 / 128 / 1e-3 |
| scheduler | warm restart T_0=40, mult=1 | 同 |
| CFG（null_label_prob） | 0.1 | 0.1 |
| guidance_scale（训练采样） | 1.25 | 1.25 |
| EMA | 0.9999 | 0.9999 |
| 参数量 | **3,652,995** | **3,655,300** |

两者参数只差 2,305（0.06%），差值全部来自 `input_adapter`（Conv2d(3→128) vs
Conv2d(4→128)）和 `output_adapter`（Conv2d(128→3) vs Conv2d(128→4)）的通道数——
**这正是「只改 channel」在参数上的确切含义**。

落盘配置已用 checkpoint 核对，与上表一致。

**这个实验能回答的问题：**

$$
\Delta\text{FID} \;=\; \text{FID}_{ch4} - \text{FID}_{ch3}
\;\;\xrightarrow{\;\text{本实验}\;}\;\;
\text{channel 数单独的效应量}
$$

**不能回答的：** 前面 46% 里 lr/预算/d_model 的贡献。这需要因子设计（至少 8 个 run），
本实验只拆出 channel 这一项。

**预期**（写下来以便事后打脸）：ch3 应该更好，但差距**远小于 46%**——因为两者训练预算
相同、模型容量相同，ch3 的优势只剩「不用为纯噪声维度浪费 25% 输出容量」。若两者 FID
接近（差距 < 10%），则说明 **11-30 那 46% 的主要贡献来自 d_model 和训练预算，而不是
channel 数**——这本身就是重要结论。

两个 run **并行**跑在同一张卡上（显存合计仅 ~3.8 GB / 16.3 GB）。单 run 约 5.2 小时
（58 s/epoch × 320，单跑时测）；并行后每 epoch 会因共享 SM 变慢，预计 7–9 小时两者同时
完成。**并行对公平性反而更好**：两个 run 同时受同等的 GPU 争用，不存在「先跑的占满带宽、
后跑的吃剩饭」这种系统偏差。

启动记录：ch3 于 17:14:36 开始（PID 624956），ch4 于 17:18:00 开始（PID 633832）。

#### 结果：预期被推翻——4-channel 每一档都赢

两个 run 于 12-01 01:15 / 01:18 跑完 320 epoch。训练与评估结果：

| 指标 | ch3 | ch4 | 谁更好 |
|---|---:|---:|---|
| best train loss | **1.2342** | 1.3105 | ch3（低 5.8%） |
| test velocity（同口径） | **1.2226** | 1.2964 | ch3 |
| 线性地板 | 1.3622 | 1.3985 | — |
| **相对地板领先** | **10.25%** | 7.30% | ch3 |
| VAE decoder ceiling | 2.650 | **2.531** | ch4 |
| **image FID $w=1.0$** | 5.163 | **4.875** | **ch4（−5.6%）** |
| **image FID $w=1.25$** | 4.688 | **4.426** | **ch4（−5.6%）** |
| **image FID $w=1.5$** | 4.337 | **4.088** | **ch4（−5.7%）** |
| **image FID $w=2.0$** | 3.933 | **3.757** | **ch4（−4.5%）** |

![paired fid](outputs_comparison_2026-11-30/paired_fid_comparison.png)

**这是一个干净的反转：ch4 在四个 $w$ 上全部更好，优势高度稳定（4.5–5.7%）。**

#### 怎么解读这个矛盾

ch3 在 velocity MSE 上全面领先（train loss 低 5.8%、相对地板领先 3 个百分点），
但 ch4 在 image FID 上全面领先约 5%。**两个指标指向相反的赢家。**

这不是第一次出现这种分歧（见「引导扫描」一节：latent Fréchet 与 image FID 也给过相反的
最优 $w$）。可能的机制：

1. **decoder 上限本身 ch4 更好**（2.531 vs 2.650）。这一项与 Flow 无关，纯粹是 VAE 的
   质量——而 ch4 的 Flow FID（4.88）距其天花板 2.53 还有 93%，ch3 的 Flow FID（5.16）
   距 2.65 还有 95%。**两者的「距天花板比例」其实非常接近**，说明差距主要来自 decoder
   而不是 Flow。
2. **velocity MSE 奖励「安全」的预测。** ch3 的 loss 更低，可能是因为 3 个 channel 里
   没有哪个是纯噪声、目标更「可预测」；但这不必然转化成更真实的图像。
3. **死通道可能不是纯粹的浪费。** 在 CFG 下，$w>1$ 的引导会把速度场向外推；多一个
   自由度，可能让这个外推有地方去，而不必挤压语义 channel。

#### 对 11-30 前文结论的修正

**「3-channel 好 46%」这个结论现在必须降级为「混杂对比下的表象」。** 在严格配对下：

- channel 数单独的效应量是 **ch4 好约 5%**（image FID），方向与前者相反；
- 之前 6.00 → 3.26 的改善，**主体来自 d_model（128→256）和训练预算（35k→125k step）**，
  不是 channel 数。

换句话说：**去死通道不是主因，模型容量和训练步数才是。** 之前把功劳记在 3-channel
头上是错的——这也是为什么必须做配对实验。

#### 仍然成立的结论

- 4-channel VAE 的 channel 2 确实是死通道（paired run 里 model 1.5361 vs linear 1.5310，
  领先 **−0.33%**；旧 run 里 +0.3%）。这个结构事实没变。
- **但死通道的存在不等于它有害。** 在同等容量和预算下，它甚至略有好处。
- 两个 VAE 的 decoder ceiling 差 0.12（2.53 vs 2.65），这部分与 Flow 无关，可能是 ch4
  在 FID 上领先的主要来源。

### 视觉：从「能认出」到「接近真实」

先看下面这张总览图再往下读。**两行 = 两个 run，七列 = 七个 $w$，所有格子用的都是同一个
噪声张量、同一个采样 seed（2026）**，所以列与列、行与行之间只差「被积分的 velocity 场」。

![guidance overview](outputs_comparison_2026-11-30/guidance_overview_all_w.png)

#### 四个可以直接从图里读出来的现象

**1. $w=0$ 的「无条件」不是杂乱无章，而是两个 run 都坍缩成糊状。**
$w=0$ 时 CFG 完全丢弃标签，因此每行 10 个格子之间**没有类别一致性**——但两个 run 的
$w=0$ 图都不是纯粹的噪声，而是可辨认的「类 CIFAR 糊糊」（有天空、有草地、有金属色块）。
说明这个模型在无条件下也学到了边缘统计，只是没有把类别分离开。

**2. $w=1.0$ 就已经分类齐整了。**
$w=1$：ch3 的飞机行里混着船和鸟，狗行里混着蛙；ch4 的十行标签大体对得上。
**但「ch4 看起来更干净」这个目测印象是错的**——量化之后两者在 $w=1$ 几乎打平
（0.422 vs 0.430），见下面的「类别纯度」小节。

**3. $w$ 升到 2.5–3 后两者都开始「过引导」，但代价形态不同。**
ch3 在 $w=2.5$ 时船行变成了统一的白船原型、鸟行变成清一色的飞鸟剪影；
ch4 在 $w=3$ 时 frog 行出现大面积绿色纹理、deer 行姿态高度雷同。
两者都能看出类内多样性收缩，形态相似，**没有明显的一边倒**。

**4. ch4 的像素方差随 $w$ 的变化更温和。**
见下表（每张图的全局 pixel std，来自 `guidance_grids.json`）。ch3 从 $w=0$ 到 $w=3$
标准差涨了 **17.6%**（0.2414 → 0.2839），ch4 只涨 **8.3%**（0.2463 → 0.2668）。
CFG 越强、单图越「极端」，ch3 的对比度被推得越狠——这与 image FID 上 ch4 更稳是一致的。

| $w$ | ch3 pixel mean | ch3 pixel std | ch4 pixel mean | ch4 pixel std |
|---:|---:|---:|---:|---:|
| 0.0 | 0.462 | 0.241 | 0.478 | 0.246 |
| 1.0 | 0.463 | 0.247 | 0.474 | 0.242 |
| 1.25 | 0.463 | 0.251 | 0.473 | 0.243 |
| 1.5 | 0.463 | 0.255 | 0.473 | 0.246 |
| 2.0 | 0.463 | 0.265 | 0.473 | 0.252 |
| 2.5 | 0.465 | 0.274 | 0.472 | 0.259 |
| 3.0 | 0.467 | 0.284 | 0.472 | 0.267 |

#### 类别纯度：目测印象被数字推翻

「这一行都是鸟」是可以量化的。把每个生成格子的 **AlexNet pool5 特征**（与 image FID
同一套特征）拿去和 10 个类别原型（各类 200 张真实 test 图像的均值）比距离，看最近的
原型是不是它自己的类。随机水平是 **0.10**。每类 40 个样本，共 400 格。

| $w$ | ch3 纯度 | ch4 纯度 | 差（ch4−ch3） |
|---:|---:|---:|---:|
| 0.0 | 0.095 | 0.097 | +0.002 |
| 1.0 | 0.422 | 0.430 | +0.008 |
| 1.25 | 0.500 | 0.510 | +0.010 |
| 1.5 | 0.548 | **0.583** | **+0.035** |
| 2.0 | **0.685** | 0.645 | **−0.040** |
| 2.5 | **0.760** | 0.708 | **−0.052** |
| 3.0 | **0.802** | 0.755 | **−0.047** |

**这里有三条要一起读：**

1. **$w=0$ 双双落在 0.095 / 0.097，即随机水平。** 这验证了纯度指标本身是可靠的
   ——没有标签时它不会凭空产生「类」。同时这也说明 $w=0$ 的图虽然看起来「像 CIFAR」，
   但**类别信息确实完全丢了**。
2. **$w=1$ 时两者只差 0.008，约 0.3 个标准误**（$\sqrt{0.43\times0.57/400}\approx0.025$）。
   **完全不显著。** 我在缩略图上第一眼觉得「ch4 的十行完美对齐、ch3 到处串门」，
   量化后是错觉。这是本轮第三次撞到「肉眼看图会骗人」。
3. **$w\ge2$ 之后 ch3 反超，而且幅度稳定（+0.04～0.05，1.6～2 个标准误）。**
   这与 image FID 的结论方向**相反**——ch4 的 FID 更好，但 ch3 的类别更清晰。

**为什么纯度和 FID 会打架？** 答案是两者惩罚的东西不同。

- **纯度只看「像不像这个类」**，不管图像质量。CFG 越强，生成越往类原型收缩，纯度自然
  单调升——它几乎就是 CFG 强度的单调函数，信息量有限。
- **FID 同时惩罚「类不对」和「纹理假、糊、塌」**。ch3 在 $w=3$ 时纯度 0.802 最高，
  但它的 pixel std 也被推高了 17.6%，图像更「硬」、更失真，FID 反而变差。

所以正确的读法是：**ch3 更容易被 CFG 推向「典型但失真」的类原型；ch4 在高 $w$ 下
更稳、更不离谱，代价是类别纯度略低。** 真正的质量判据仍然是 image FID。

**逐类看，两个 run 的短板完全一致：`dog` 和 `ship`。**

| 类 | ch3 $w=3$ | ch4 $w=3$ | 主要混淆去向 |
|---|---:|---:|---|
| deer | 0.95 | 0.90 | — |
| bird | 0.93 | 0.95 | — |
| airplane | 0.90 | 0.90 | ch4 有 3/40 判成 ship |
| horse | 0.90 | 0.85 | — |
| truck | 0.88 | 0.77 | ch4 有 4/40 判成 automobile |
| automobile | 0.82 | 0.68 | ch4 有 5 + 4 判成 ship / truck |
| frog | 0.70 | 0.68 | 两者各有 7–9 个判成 bird |
| cat | 0.75 | 0.70 | 两者各有 7–8 个判成 bird |
| **dog** | **0.62** | **0.60** | **两者各有 12–14 个判成 cat** |
| **ship** | **0.57** | **0.52** | **ch3 有 16/40 判成 airplane；ch4 有 19/40** |

两条结构性问题，与 channel 数无关：

- **`dog → cat`**：猫狗在 32×32 上本来就难分；两个 run 的混淆量几乎一样（14 vs 12），
  说明这是**分辨率的下限**，不是模型的问题。
- **`ship → airplane`**：这是最严重的单点故障，ch4 甚至更糟（19/40）。船和飞机共享
  「天空/水面 + 灰白细长主体 + 蓝色背景」的构图，在池化后的 256 维特征里高度重叠。
  想修它得靠 token-level label 注入或更高分辨率，光调 $w$ 没用。

逐类完整数字见 `outputs_comparison_2026-11-30/grid_purity.md`。

#### 单档对比图（含真实图像参照行）

每张图三行：真实 test 图像 / ch3 / ch4，同一列噪声完全相同。

| 文件 | 说明 |
|---|---|
| `guidance_compare_w0.png` | 纯无条件，看「没有标签时长什么样」 |
| `guidance_compare_w1.png` | 普通条件采样 |
| `guidance_compare_w1.25.png` | 旧 4-channel 训练的默认采样档 |
| `guidance_compare_w1.5.png` | |
| `guidance_compare_w2.png` | 本批 image FID 最好的一档 |
| `guidance_compare_w2.5.png` | 开始过引导 |
| `guidance_compare_w3.png` | 明显过引导，颜色饱和、姿态塌缩 |

全部位于 `outputs_comparison_2026-11-30/`。

#### 单 run 网格（10×10，每行一个类）

`guidance_grid_ch3_w{0,1,1.25,1.5,2,2.5,3}.png` 与
`guidance_grid_ch4_w{0,1,1.25,1.5,2,2.5,3}.png`，同样是共享噪声 seed 2026。

> ⚠️ **这批图与 image FID 表不是同一批样本。** 上表 FID 来自 `eval_image_fid.py`
> （10k 样本，seed 777+1，不保存图片）；这里的网格来自新写的 `plot_guidance_grids.py`
> （100 样本，seed 2026）。两者同 checkpoint、同 EMA、同 50-step Euler，但采样批次不同。
> **图只能当定性佐证，别拿去反推 FID。**

> 📌 **同一性自检**：所有网格共享同一张噪声张量。ch3 用其前 3 个 channel，ch4 用全部 4 个
> （`--run` 的通道数不同时，脚本把最宽的那份噪声切片，保证 ch3 看到的就是 ch4 的
> channel 0..2）。所以「同一列」在语义上是真正配对的。

旧报告里 `sweep_ema/guidance_grid_w{1,1.25,1.5,2}.png` 来自 11-29 的 d256 3-channel run，
和上面的配对 run 不是同一个模型，不要混用。

### 怎么解释这一切（12-01 修正）

**11-30 的解释是错的，这是修正后的版本。**

11-30 的说法是「4-channel 的 Flow 把容量花在纯噪声维度上，所以学不动」。配对实验证明
这个说法**站不住**：在同等容量和预算下，ch4 的 image FID 反而更好（4.88 vs 5.16）。

修正后的证据链：

1. 4-channel 的 channel 2 确实是纯噪声（SNR 0.0011），模型在它上面零学习
   （paired run: 领先线性地板 **−0.33%**）。**这个结构事实成立。**
2. **但「零学习」不等于「有害」。** 配对对照下 ch4 在四个 $w$ 上都赢约 5%。
3. 两个 VAE 的 decoder ceiling 是 2.531（4-ch）vs 2.650（3-ch）——**ch4 的 decoder
   本身就更好**。这可能是 ch4 在 FID 上领先的主因，与 Flow 无关。
4. 11-30 的 46% 改善，**主体来自 d_model（128→256）和训练步数（35k→125k）**。配对实验
   把这两项固定后，channel 数的净效应只剩约 5%，而且方向反过来。

**一个仍然成立的教训：** velocity MSE 和 image FID 反复给出相反的赢家（EMA 那次、
latent Fréchet vs image FID、现在的 ch3 vs ch4）。**评估生成模型必须用 image FID。**

---

## 三路对比：d_model 128 vs 256（12-01 增补）

配对实验（只差 channel 数）证明 channel 不是主因，那**主因到底是什么**？这一节直接量它。
三个 run 的训练配方完全相同，只有两项不同：

| run | d_model | latent channels | 参数量 | 共用 VAE | 作用 |
|---|---:|---:|---:|---|---|
| ch3 d128 | 128 | 3 | 3,652,995 | 是 | baseline |
| **ch3 d256** | **256** | **3** | **14,547,715** | **是（与上一行完全相同）** | **只翻了 d_model** |
| ch4 d128 | 128 | 4 | 3,655,300 | 否（自己的 4-ch VAE） | channel 对照组 |

训练配置逐项相同：320 epoch / batch 128 / lr 1e-3 / EMA 0.9999 / CFG label dropout 10% /
AdaLN-Zero / 2d positional embedding / conv2d adapters / 同一个 `sampling_seed`。

> **这一节比配对实验更干净。** 配对实验里 ch3 和 ch4 最后还要各自经过不同的 VAE decoder
> 才能出图，那 5% 里混着 decoder 质量。**ch3 d128 和 ch3 d256 用的是同一个 `vae_best.pt`**，
> 所以两者 FID 的差距**全部来自 Flow 本身**，没有 decoder 混杂。

![summary](outputs_comparison_2026-11-30/three_way/summary.png)

### 结果：d256 在两个指标上同时赢，且优势远大于 channel 数

**image FID（越低越好）**

| $w$ | ch3 d128 | **ch3 d256** | ch4 d128 | d256 相对 d128 | d256 相对 ch4 |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 5.163 | **4.159** | 4.875 | **−19.4%** | −14.7% |
| 1.25 | 4.688 | **3.786** | 4.426 | **−19.2%** | −14.5% |
| 1.5 | 4.337 | **3.519** | 4.088 | **−18.9%** | −13.9% |
| 2.0 | 3.933 | **3.264** | 3.757 | **−17.0%** | −13.1% |

**类别纯度（越高越好，随机水平 0.10）**

| $w$ | ch3 d128 | **ch3 d256** | ch4 d128 | d256 相对 d128 |
|---:|---:|---:|---:|---:|
| 0 | 0.095 | 0.105 | 0.097 | +0.010 |
| 1 | 0.422 | **0.458** | 0.430 | **+0.036** |
| 1.25 | 0.500 | **0.550** | 0.510 | **+0.050** |
| 1.5 | 0.548 | **0.602** | 0.583 | **+0.054** |
| 2 | **0.685** | 0.680 | 0.645 | −0.005 |
| 2.5 | **0.760** | 0.740 | 0.708 | −0.020 |
| 3 | **0.802** | 0.780 | 0.755 | −0.022 |

**三条结论：**

1. **d_model 的杠杆约为 channel 数的 3.4 倍。** 同等预算下，把 d_model 从 128 翻到 256
   换来 **17–19% 的 FID 改善**；把 channel 从 3 换成 4 只换来 **4.5–5.7%**。
   而且前者还是**在同一个 VAE 下**拿到的（没有 decoder 帮忙），后者有。
2. **d256 在两个指标上方向一致。** 这是本项目第一次看到 FID 和纯度**不打架**——
   d256 在 $w\le1.5$ 同时赢 FID 和纯度。之前 ch3-vs-ch4 那次两者方向相反，是因为
   channel 数只动了「容量里的冗余维度」，而 d_model 动的是**整个表征宽度**。
3. **两个指标都在高 $w$ 处被 CFG 饱和掉。** FID 的相对优势从 −19.4%（$w=1$）收窄到
   −17.0%（$w=2$）；纯度的优势在 $w\ge2$ 甚至翻负。**CFG 越强，容量越不重要**——
   因为强引导把样本往类原型上推，模型只需要「画对原型」，不需要「画对个体」。

### 剩余空间还剩多少

把 FID 减去各自 VAE 的 decoder 下限，得到「Flow 还能改进的部分」：

| run | $w=1$ | $w=1.25$ | $w=1.5$ | $w=2$ |
|---|---:|---:|---:|---:|
| ch3 d128 | +2.513 | +2.038 | +1.687 | +1.283 |
| **ch3 d256** | **+1.509** | **+1.136** | **+0.869** | **+0.614** |
| ch4 d128 | +2.344 | +1.895 | +1.557 | +1.226 |

**d256 关掉了 d128 相对天花板多余误差的 40%（$w=1$）到 52%（$w=2$）。**
注意这是**归一化之后**的比例——看起来比 19% 大，因为它扣掉了「GF 再完美也补不上的
decoder 误差」这个固定底。

但即使 d256，在 $w=2$ 时仍比天花板高 **0.61**（相对值 +23%）。**加大 d_model 还没到头。**

### 但视觉上，19% 的 FID 差距看起来没那么大

把同一噪声起点下 d128 和 d256 的网格逐格比较：

| 对照 | 每格 RMS 差 |
|---|---:|
| ch3 d128 vs **ch3 d256** | **0.038 – 0.080** |
| ch3 d128 vs ch4 d128 | 0.31 |

**d256 的图与 d128 的相似度比 ch4 高 4–8 倍。** 放大看狗这一行：d256 画的**是同一类、
同一姿态的狗，只是五官分离更清楚、纹理更实**；d128 的则糊成一团。这解释了为什么
缩略图上两行「看起来几乎一样」——**扩容改善的是细节尺度，不是语义布局**。

> **看图的一个反直觉教训：** 19% 的 FID 改善在这个分辨率下**肉眼几乎不显眼**。
> 以后判断「模型变好了没有」，别指望肉眼，看 FID。这也是本项目第四次踩到
> 「肉眼看图会骗人」。

### 这对「下一步」意味着什么

之前排在第 1 位的「d_model 立方体（128/256/512 × ch3/ch4）」里，**ch3/ch4 这一维已经
可以砍掉了**——配对实验证明它只值 5%，而 d_model 值 19%。

产物：`outputs_comparison_2026-11-30/three_way/`（`summary.png`、`fid_lines.png`、
`guidance_overview_all_w.png`、`guidance_compare_w{0,1,1.25,1.5,2,2.5,3}.png`、
`guidance_grid_{ch3_d128,ch3_d256,ch4_d128}_w*.png`、`grid_purity.json` / `.md`、
`summary.json`）。脚本：`plot_three_way_fid.py`、`plot_three_way_summary.py`。

---

## 2×2 因子实验：容量与 channel 是替代品（12-02 完成）

三路对比缺了最后一个角。12-02 补跑了 **ch4 d256**（配置与 ch3 d256 逐字段相同，只改
`--latent-channels 4` 和对应 VAE），四路凑成完整的 2×2 因子设计：

| run | d_model | channels | 参数量 | best loss | VAE |
|---|---:|---:|---:|---:|---|
| ch3 d128 | 128 | 3 | 3,652,995 | 1.2342 | 3-ch |
| ch4 d128 | 128 | 4 | 3,655,300 | 1.3105 | 4-ch |
| ch3 d256 | 256 | 3 | 14,547,715 | 1.2224 | 3-ch |
| **ch4 d256** | **256** | **4** | **14,552,324** | **1.3009** | 4-ch |

![four way fid](outputs_comparison_2026-11-30/four_way/fid_cube.png)

### 结果

| $w$ | ch3 d128 | ch4 d128 | ch3 d256 | **ch4 d256** |
|---:|---:|---:|---:|---:|
| 1.0 | 5.163 | 4.875 | 4.159 | **4.124** |
| 1.25 | 4.688 | 4.426 | 3.786 | **3.737** |
| 1.5 | 4.337 | 4.088 | 3.519 | **3.471** |
| 2.0 | 3.933 | 3.757 | 3.264 | **3.235** |

### 同一效应在两个水平上各测一次——这是 2×2 设计的全部价值

| 效应 | $w=1$ | $w=1.25$ | $w=1.5$ | $w=2$ |
|---|---:|---:|---:|---:|
| **channel 3→4 的收益，d128 下** | −5.6% | −5.6% | −5.7% | −4.5% |
| **channel 3→4 的收益，d256 下** | **−0.8%** | **−1.3%** | **−1.4%** | **−0.9%** |
| **d_model 128→256 的收益，ch3 下** | −19.4% | −19.3% | −18.8% | −17.0% |
| **d_model 128→256 的收益，ch4 下** | −15.4% | −15.6% | −15.1% | −13.9% |

**存在稳定的负交互：实测值比「可加」预测差 3.8–5.0%（四个 $w$ 一致）。**

$$ \text{FID}_{\text{actual}} \approx 1.04 \times \text{FID}_{\text{ch3,d256}} \times \frac{\text{FID}_{\text{ch4,d128}}}{\text{FID}_{\text{ch3,d128}}} $$

| 符号 | 含义 |
|---|---|
| $\text{FID}_{\text{ch4,d128}} / \text{FID}_{\text{ch3,d128}}$ | channel 4 在 d128 下的相对收益（约 0.944） |
| $\text{FID}_{\text{ch3,d256}}$ | 只翻容量的基线 |
| 系数 1.04 | 交互项：两个改动一起做时，收益**少于**各自之和 |

## 这推翻了 11-30 给 ch4 优势找的解释

11-30 曾把 ch4 d128 领先的 5% 归因于「**4-channel VAE 的 decoder 本身就更好**
（ceiling 2.531 vs 2.650）」。**这个解释现在站不住了：**

> 如果那 5% 真来自 decoder 质量，那么 **ch4 d256 相对 ch3 d256 也该领先 5%**——因为
> ch4 d256 和 ch4 d128 共用同一个 4-channel VAE、同一个 decoder。**实测只有 0.8–1.4%。**

**所以 ch4 在 d128 下的 5% 优势不是 decoder 给的，而是「容量不足时多一个自由度有利」
这件事给的。** 一个合理的机制：d128 容量不够，在 CFG 强引导下速度场被外推时无处可去；
多一个 channel（哪怕统计上是纯噪声）提供了一条**泄压通道**，压力不必全挤在语义 channel 上。
d256 容量够了，这条泄压通道就不再必要——交互为负。

## 对「最大杠杆」的最终排序

| 排名 | 杠杆 | 幅度 | 证据强度 |
|---|---|---|---:|
| 1 | **d_model 128→256** | **−14% ~ −19%** | ★★★ 同一 VAE，且在 **ch3 和 ch4 两个水平下都验证** |
| 2 | **CFG** | 至少 −16%（$w=1\to2$） | ★☆☆ 混了 40 epoch 续训；真实值可能更高 |
| 3 | channel 3→4 | −5%（d128）→ **−1%（d256）** | ★★★ 2×2 完整 |
| — | VAE decoder 质量 | ceiling 2.53 / 2.65 | 是**全局天花板**，不是可选杠杆 |

**d_model 是确定的头号杠杆，而且是四个 run 里唯一在两个正交水平上都成立的因素。**

### 类别纯度上也重现了同样的交互

![four way summary](outputs_comparison_2026-11-30/four_way/summary.png)

| $w$ | ch3 d128 | ch4 d128 | ch3 d256 | ch4 d256 |
|---:|---:|---:|---:|---:|
| 0 | 0.095 | 0.097 | 0.105 | 0.098 |
| 1 | 0.422 | 0.430 | 0.458 | 0.438 |
| 1.25 | 0.500 | 0.510 | 0.550 | 0.532 |
| 1.5 | 0.548 | 0.583 | 0.602 | 0.590 |
| 2 | 0.685 | 0.645 | 0.680 | 0.668 |
| 2.5 | 0.760 | 0.708 | 0.740 | 0.708 |
| 3 | 0.802 | 0.755 | 0.780 | 0.735 |

**channel 3→4 对纯度的效应（百分点，正 = ch4 更好）：**

| 水平 | $w=1$ | $w=1.25$ | $w=1.5$ | $w=2$ | $w=2.5$ | $w=3$ |
|---|---:|---:|---:|---:|---:|---:|
| d128 下 | +0.8 | +1.0 | **+3.5** | −4.0 | −5.2 | −4.7 |
| **d256 下** | **−2.0** | **−1.8** | **−1.2** | **−1.2** | **−3.2** | **−4.5** |

纯度上这个交互**更强也更早**：在低 $w$（1–1.5），ch4 在 d128 下还能带来 +1~3.5 个点，但在
d256 下**直接变成负的**（−1.2 ~ −2.0）。这与 FID 的结论同向——**容量一旦够，多出来的
channel 对类别对齐也没有帮助，甚至略有损害**。

### 视觉：四路网格

![four way grid](outputs_comparison_2026-11-30/four_way/guidance_overview_all_w.png)

图中两行 d256 的网格在缩略图上几乎难以区分——这与 FID 只差 1% 完全一致，也再次印证了
「缩略图上 1% 的差距不可见」。

### 本轮新增产物

`outputs_comparison_2026-11-30/four_way/`：`fid_cube.png` / `.json`（四路 FID 折线）、
`summary.png`（FID + 纯度双面板）、`guidance_overview_all_w.png`（4×7 总览）、
`guidance_compare_w{0,1,1.25,1.5,2,2.5,3}.png`（单档五行图：真实 + 四路）、
`guidance_grid_{ch3_d128,ch4_d128,ch3_d256,ch4_d256}_w*.png`、
`grid_purity.json` / `.md`、`summary.json`。

训练产物：`outputs_flow_transformer_mae_latent4_ds2_conv2d_d256_h8_l12_cfg10_ema9999_sampled_bs128_e320/`
（best loss 1.3009，14,552,324 参数，320 epoch，耗时 9.4 h——GPU 功耗墙把速度压到
105 s/epoch）。

---

## AdaLN 消融：调制 vs 注入（12-04 完成）

### 动机与设计

AdaLN-Zero 每层用一个 `Linear(d, 6d)` 从全局条件生成 scale / shift / gate，在 d256
下吃掉 **4,737,024 参数 = 总参数的 32.6%**。这些参数值不值得？

**直接删掉 AdaLN 不行**：条件是 `/flow_matching.py` 里标签的**唯一入口**，删了就变成无条件
模型，CFG 失去意义（$v_{cond}\equiv v_{uncond}$），而且无法与有条件的 baseline 比 FID。

所以对照的设计是：**时间与类别条件全部保留、CFG 完全可用，只改变条件进入网络的方式。**

| 模式 | 条件怎么进网络 | 参数量 |
|---|---|---:|
| `ada_ln_zero`（baseline） | 每层 `Linear(d,6d)` 生成 scale/shift/gate | 14,552,324 |
| **`token_inject`（新）** | 每层把同一个条件向量**加到 token 上**，block 用普通 LayerNorm | **9,827,588（−32.6%）** |

```python
# token_inject 的核心：condition 在每一层重新注入，不是只在入口加一次
hidden = hidden + condition[:, None, :]
attention_output, _ = self.attn(self.norm1(hidden), ...)
hidden = hidden + attention_output
return hidden + self.mlp(self.norm2(hidden))
```

> **为什么每层注入而不是只在入口加一次**：只在入口加，12 层 attention/MLP 会把条件
> 冲淡，那就把「没有 AdaLN」和「条件被深度稀释」混为一谈了。每层注入让两种模式在
> **条件强度**上对等，差异只剩「调制」vs「相加」。

两个 run 除 `conditioning` 外逐字段相同（ch4 / d256 / 320 ep / bs128 / lr1e-3 /
EMA 0.9999 / CFG dropout 10% / 同一个 4-channel VAE）。

### 结果：两个指标在同一个 $w$ 处翻转

| $w$ | AdaLN image FID | token_inject | 差 | AdaLN 纯度 | token_inject | 差 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | — | — | — | 0.098 | 0.080 | −1.8 pp |
| **1.0** | 4.124 | **4.040** | **−2.05%** | 0.438 | **0.457** | **+1.9 pp** |
| **1.25** | 3.737 | **3.710** | **−0.72%** | 0.532 | **0.560** | **+2.8 pp** |
| 1.5 | **3.471** | 3.490 | +0.56% | 0.590 | **0.605** | +1.5 pp |
| 2.0 | **3.235** | 3.311 | **+2.34%** | **0.668** | 0.653 | −1.5 pp |
| 2.5 | — | — | — | **0.708** | 0.685 | −2.3 pp |
| 3.0 | — | — | — | **0.735** | 0.728 | −0.7 pp |

**FID 与纯度都在 $w\approx1.5$ 附近交叉。** 两个独立指标给出同一个翻转点，这不是噪声。

### 决定性检验：`ship → airplane`（我最初的假设被部分推翻）

设计这个实验时的预期是：token 注入提供**逐 token 的局部约束**，应该能修好本项目最顽固的
混淆（`ship → airplane`，AdaLN 下 40–48%）。

| $w$ | AdaLN: ship→airplane | token_inject: ship→airplane | 结论 |
|---:|---:|---:|---|
| 1.0 | 35% | **30%** | ✅ 假说成立 |
| 1.5 | 38% | **32%** | ✅ 假说成立 |
| 2.0 | **40%** | **48%** | ❌ **反向** |
| 3.0 | **38%** | **52%** | ❌ **反向** |

**低 $w$ 下 token_inject 确实改善，高 $w$ 下反而更糟。** 假说只在弱引导区间成立。

### 机制：两条通路，各有各的失效区

```
AdaLN（每层调制）
  优势 = 12 层 × 6 组独立 scale/shift/gate，强引导时有大量缓冲自由度
  劣势 = 全局调制，无法区分 token，弱引导时局部约束不足

token_inject（每层相加）
  优势 = 条件逐 token 注入，弱引导时局部信息更直接
  劣势 = 只有一条线性通路、无门控，强引导时被外推冲垮
```

**这与 2×2 实验的结论一脉相承**：强 CFG 外推需要**自由度做泄压**。AdaLN 的 gate 就是这个
自由度；token_inject 没有，所以 $w\ge2$ 时被推垮，`ship→airplane` 从 30% 恶化到 52%。

### 一个意外的发现：AdaLN 隐含提供了训练稳定性

`CosineAnnealingWarmRestarts` 的 `T_0=40`，在 epoch 40/80/120/160/200 处学习率从
$\eta_{\min}=5\times10^{-5}$ 跳回 $\eta_{\max}=10^{-3}$（**20 倍跃升**）。两个 run 在重启点的
表现：

| 重启 epoch | AdaLN | token_inject |
|---:|---:|---:|
| 40 | 17.69 | **385.49** |
| 80 | 1.32 | **1.84** |
| 120 | 1.32 | **11.79** |
| 160 | 1.32 | **5.34** |
| 200 | 1.31 | **4.62** |

**AdaLN 从第 2 个周期起完全免疫重启；token_inject 五次全爆，最大 385 倍。**

机制：AdaLN 的输出是 `gate × block_output`，而 gate 由条件调制、初始为零，**参数突跳时
gate 本身会抑制异常激活**。token_inject 把条件直接加进残差流，没有门控，参数一动就
直冲整个网络。

> **这是 AdaLN 一个之前没被认识到的隐性收益**：它不只提供表达能力，还提供了训练稳定性。
> 本项目之前只把 AdaLN 当成"条件注入方式"，这个发现改变了它的定位。

### 训练 loss：几乎完全等价

| | AdaLN | token_inject |
|---|---:|---:|
| best loss | 1.300929 | 1.301458（**+0.04%**） |
| best epoch | 320 | 316 |
| 参数 | 14,552,324 | **9,827,588** |

**这是本项目的第五次「loss 看不出差别、但下游指标有结构性差异」**——loss 打平，FID 和
纯度却在 $w=1.5$ 处翻转。

### 结论

**AdaLN 不是"更好的注入方式"，而是"更适合强引导和稳定训练"的方式。**

| 维度 | 赢家 | 幅度 |
|---|---|---|
| 参数量 | **token_inject** | **−32.6%（省 4.72 M）** |
| train loss | 平 | 0.04% |
| FID @ $w\le1.25$ | token_inject | −0.7% ~ −2.1% |
| FID @ $w\ge1.5$ | **AdaLN** | +0.6% ~ +2.3% |
| 纯度 @ $w\le1.5$ | token_inject | +1.5 ~ +2.8 pp |
| 纯度 @ $w\ge2$ | **AdaLN** | +0.7 ~ +2.3 pp |
| **训练稳定性** | **AdaLN** | 重启免疫 vs 反复爆（最大 385×） |

**本项目继续用 AdaLN**，理由有三：

1. 实际推荐的采样区间是 $w=1.5\sim2.0$（以 image FID 为准），**那里 AdaLN 更好**；
2. 训练稳定性差一个数量级，在更长训练或更大模型上会是真问题；
3. 省下的 32.6% 参数在当前规模不构成瓶颈——**真正的瓶颈是 VAE 天花板（2.53），
   不是模型容量**。

**token_inject 的适用场景**：参数量是硬约束，或采样只用 $w\approx1$（不追求强引导）。

### 代码改动与产物

- `flow_matching.py`：新增 `PlainTransformerBlock`、`CONDITIONING_MODES`，
  `token_inject` 走「每层把 condition 加到 token」的路径；`ada_ln_zero` 路径不变
- `config.py` / `train_flow_matching.py`：新增 `--conditioning {ada_ln_zero,token_inject}`
- `tests/test_flow_cfg.py`：新增 4 个测试（能构建、无 AdaLN 模块、**CFG 仍有效**、非法模式被拒）
  → 全部 36 个测试通过
- 训练产物：`outputs_flow_transformer_mae_latent4_ds2_conv2d_d256_h8_l12_cfg10_ema9999_tokeninject_bs128_e320/`
- 评估：`image_fid_tokeninject_w{1.0,1.25,1.5,2.0}.json`、
  `outputs_comparison_2026-11-30/cond_ablation/grid_purity.json` / `.md`

---

## 下一步（按证据强度排序）

| 优先级 | 动作 | 状态 | 预期收益 | 理由 |
|---|---|---|---|---|
| 1 | **d_model 继续往上走：256 → 512**（ch 固定在 3） | 未做 | **高** | 三路对比证明 d_model 的价值是 channel 数的 3.4 倍（19% vs 5%），且是同一 VAE 下的净效应 |
| 2 | **在 d256 上继续加训练预算** | d256 已到 320 ep，可续 | **高** | d256 在 $w=2$ 距其 ceiling 仍高 0.61；three-way 显示损失曲线仍在降 |
| 3 | **token-level label 注入** | **已完成（12-04）** | 中高 | 实测只在 $w\le1.5$ 有效（`ship→airplane` 38%→32%），$w\ge2$ 反而恶化到 52%；且训练稳定性差一个数量级。**结论：不替换 AdaLN**，见「AdaLN 消融」一节 |
| 4 | **把 $w$ 的最优点从 latent 指标换成 image FID** | 已发现分歧 | 中（近零成本） | latent Fréchet、类别纯度、image FID 三者给出三个不同的最优 $w$；只有 image FID 惩罚「失真」，应以它为准 |
| 5 | **提高分辨率以解 `dog→cat`** | 未做 | 中 | 两个 run 都把 30–35% 的 dog 判成 cat，且混淆量几乎相同——这是 32×32 的分辨率下限，不是模型问题 |
| 6 | **decoder-aware perceptual loss（LPIPS/SSIM）** | 可选 | 小到中 | 残余差距里有多少是端点模糊，值得用低权重 perceptual 项试探 |

不建议再做的事：

- 继续在 velocity MSE 上做超参搜索——这个指标本身分辨不出好坏（见地板一节）；
- 单纯把 head 数翻倍——已证与 velocity 无关（h4 vs h8 差 0.025%）；
- **为了「去掉死通道」而减少 channel 数**——配对实验证明这会让 image FID 变差约 5%；
- **再扫 channel 数**——配对实验（5%）和三路对比（d_model 19%）已经把这一维的价值定死；
  立方体扫描里的 ch3/ch4 维度可以直接砍掉。
- **拿目录名当配置**——`bs256` 的目录实际跑的是 batch 512，见「配置并未完全对齐」；
- **为了提纯度而加大 $w$**——纯度几乎就是 CFG 强度的单调函数，$w=3$ 时最佳但 image FID
  已经开始变差（pixel std 被推高 17.6%）；纯度上升不等于质量上升。

具体执行顺序：

1. ~~补一个对齐配置的 4-channel run~~ **已完成**（12-01 配对实验）：channel 净效应是
   ch4 好约 5%，方向与 11-30 相反。
2. ~~把 d_model × channel 做成立方体~~ **已缩减为只扫 d_model**：三路对比证明 channel 只值
   5%、d_model 值 19%，ch3/ch4 那一维不用再扫。下一步是 d_model 256 → 512。
3. 在最优配置上续训，用 **image FID**（不是 velocity loss，也不是类别纯度）选 checkpoint。
4. 并行实现 token-level label 注入：把类别 embedding 作为每个 token 的额外输入，
   与 AdaLN 的全局调制形成「全局 + 局部」双层条件。这是目前唯一有证据能修
   `ship→airplane`（40–48% 混淆）的手段。
5. 采样默认值从 $w=1.25$ 改为 $w=1.5\sim2.0$，以 image FID 为准。

---

## 产物清单

### 12-01 配对对照实验

- `outputs_paired_ch3_d128_h8_l12_cfg10_ema9999_bs128_e320/`（3,652,995 参数）
- `outputs_paired_ch4_d128_h8_l12_cfg10_ema9999_bs128_e320/`（3,655,300 参数）
  两个目录各含 `flow_matching_best.pt` / `flow_matching_epoch.pt` /
  `flow_matching_best.png` / `image_fid_{ch3,ch4}_w{1.0,1.25,1.5,2.0}.json` /
  `velocity_floor/`
- `outputs_comparison_2026-11-30/paired_fid_comparison.png`：配对 FID 曲线
- `outputs_comparison_2026-11-30/paired_training_curves.png`：配对训练曲线
- `outputs_comparison_2026-11-30/guidance_overview_all_w.png`：2×7 总览
  （行 = ch3/ch4，列 = $w\in\{0,1,1.25,1.5,2,2.5,3\}$，共享噪声 seed 2026）
- `outputs_comparison_2026-11-30/guidance_compare_w{0,1,1.25,1.5,2,2.5,3}.png`：
  单档三行图（真实 / ch3 / ch4）
- `outputs_comparison_2026-11-30/guidance_grid_{ch3,ch4}_w{0,1,1.25,1.5,2,2.5,3}.png`：
  单 run 的 10×10 网格
- `outputs_comparison_2026-11-30/guidance_grids.json`：上述网格的 seed、$w$ 列表、
  每张图的 pixel mean / std
- `outputs_comparison_2026-11-30/grid_purity.json` / `.md`：类别纯度
  （AlexNet pool5 原型，每类 40 样本，$w=0\sim3$）
- 新脚本：`plot_guidance_grids.py`（配对网格）、`measure_grid_purity.py`（纯度）、
  `plot_three_way_fid.py`、`plot_three_way_summary.py`
- 日志：`logs/paired_ch3_ch3.log`、`logs/paired_ch4_ch4.log`、`logs/paired_fid.log`

### 12-01 三路对比（d_model 128 vs 256）

- `outputs_comparison_2026-11-30/three_way/summary.png`：双面板汇总（FID + 纯度）
- `outputs_comparison_2026-11-30/three_way/fid_lines.png` / `.json`：三路 FID 折线
- `outputs_comparison_2026-11-30/three_way/guidance_overview_all_w.png`：3×7 总览
- `outputs_comparison_2026-11-30/three_way/guidance_compare_w{0,1,1.25,1.5,2,2.5,3}.png`：
  单档四行图（真实 / ch3 d128 / ch3 d256 / ch4 d128）
- `outputs_comparison_2026-11-30/three_way/guidance_grid_{ch3_d128,ch3_d256,ch4_d128}_w*.png`
- `outputs_comparison_2026-11-30/three_way/grid_purity.json` / `.md`：三路纯度
- `outputs_comparison_2026-11-30/three_way/summary.json`：汇总数据（FID + 纯度对齐后的版本）
- 第三方 run 复用：`outputs_flow_transformer_mae_latent3_ds2_conv2d_d256_h8_l12_cfg10_ema9999_sampled_bs128_e320/`
  （d256 / ch3，14,547,715 参数，best loss 1.2224，与两个 paired run **共用同一个 VAE**）
- 启动脚本：`/tmp/launch_paired.sh`（顺序版，已停用）、`/tmp/paired_fid.sh`

### 11-29～11-30 3-channel Flow 轮

- `outputs_flow_transformer_mae_latent3_ds2_conv2d_d256_h8_l12_cfg10_ema9999_sampled_bs128_e320/`
  - `flow_matching_best.pt`（best loss 1.2224）/ `flow_matching_epoch.pt`
  - `training_curve.png`：320 epoch 训练曲线
  - `flow_matching_best.png`、`sweep_ema/guidance_grid_w{1,1.25,1.5,2}.png`
  - `sweep_ema/guidance_sweep.json` / `.md`：latent Fréchet、分离度、std ratio
  - `image_fid_latent3_ema_w{1.0,1.25,1.5,2.0}.json`：**image-space FID**
  - `velocity_floor/`：同口径 test velocity 与逐 channel 分解（model 1.2153）
- `outputs_vae_latent3_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_ceiling_fid.json`
- `outputs_vae_latent4_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_ceiling_fid.json`
- `outputs_comparison_2026-11-30/`：`latent3_sweep.png`（四联图）、
  `image_fid_cross_vae.png`（跨 VAE 对比）
- 新脚本：`eval_image_fid.py`、`eval_vae_ceiling_fid.py`、
  `plot_image_fid.py`、`plot_latent3_sweep.py`
- 日志：`logs/flow_transformer_mae_latent3_ds2_conv2d_d256_h8_l12_cfg10_ema9999_bs128_e320.console.log`、
  `logs/eval_latent3_d256_ema.log`、`logs/eval_image_fid_latent3_vs_4.log`、
  `logs/eval_image_fid_retry.log`、`logs/eval_image_fid_w2.log`

> 评估期间外部进程 `llama-server` 曾占用约 12 GB 显存，导致 $w=1.5$ 与 latent4 的 CFG
> 评估 OOM 一次；外部进程退出后用 `--batch-size 128` 重跑成功。所有最终数字都来自重跑。

### 11-28 CFG 轮

- `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200/`
  - `flow_matching_best.pt` / `flow_matching_epoch.pt`：CFG 微调（best loss 1.326022）
  - `guidance_sweep.json` / `.md` / `.png`：引导扫描
  - `guidance_grid_w{0,1,1.25,1.5,2,3,4}.png`：每个 $w$ 的生成网格
  - `velocity_floor.json` / `.md` / `.png`：地板与逐 channel 分解
  - `image_fid_latent4_cfg_w{1.25,2.0}.json`：本轮补测的 image FID
- `outputs_flow_cfg_baseline_d128_eval/`：pre-CFG baseline 的同协议评估，
  含 `real_latent_decode_grid.png`（VAE 解码上限对照）
- `outputs_flow_cfg_ema_d128_eval/`：EMA checkpoint 的同协议评估
- 新脚本：`eval_flow_guidance.py`、`analyze_velocity_floor.py`、`plot_guidance_sweep.py`
- 新测试：`tests/test_flow_cfg.py`（9 个）
- 日志：`logs/flow_transformer_mae_conv2d_d128_h8_l12_cfg10_bs256_e160to200.console.log`、
  `logs/eval_cfg_sweep_d128.log`、`logs/eval_cfg_baseline_d128.log`、`logs/eval_ema_d128.log`

> 注意：`data/` 下原有文件在本次会话中出现了 drvfs 权限损坏（大量文件模式变成 `000`），
> 已用 Windows 侧重新复制出 `data_rw/`（50,000 train + 10,000 test，全部实测可读）。
> 训练与评估都使用 `--data-dir data_rw`；原 `data/` 未改动。

### 11-29 3-channel VAE

- `outputs_vae_latent3_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/`：
  `vae_best.pt` / `vae_latest.pt` / `best_reconstruction.png` / `latest_reconstruction.png`
- `vae_latent3_vs_latent4_mae.json`：同协议重建指标 + 逐 channel SNR 对照
- 日志：`logs/vae_latent3_ds2_mae_bs256_e100.log`
- `eval_vae_mean_vs_sample.py` 新增 `--data-dir`

### 11-26/11-27 Flow 轮（此前）

四个 Flow run 在 `outputs_flow_transformer_mae_*_sampled_*` 下：

- `d512`：`experiment_summary.md`（最完整的单轮总结）、`latent_distribution.md/.json`、
  `heldout_velocity.json`、`flow_matching_best.png` / `flow_matching_best_100steps.png`。
- `d128/h8` 与 `d128/h8+EMA`：`heldout_velocity.json`（EMA run 另含 `_ema` / `_raw`）。
- `d128/h4`：只有 `flow_matching_best.png` 与 checkpoint。

---

## 一句收尾

VAE 已经把「图像能不能压成好 latent」答完了；11-28 把「为什么 Flow 还不够好」拆到了可执行
的程度：**loss 已经贴着地板（1.31 vs 线性 1.40），CFG 证明条件强度不是主瓶颈（最好只降 3%），
EMA 证明分布指标比 loss 更诚实（−4.0%）**。

11-29～11-30 把 3-channel 的 strong run（d256 / 320 ep）做出来，image FID 从 6.00 降到
**3.26**，看上去像是「去掉死通道」的胜利。

**但 12-01 的配对实验把这个归因推翻了。** 两个只差 channel 数的 run 表明：

- velocity loss：ch3 更好（1.2226 vs 1.2964，相对地板领先 10.25% vs 7.30%）；
- **image FID：ch4 更好，四个 $w$ 全档领先约 5%**（4.88/4.43/4.09/3.76 vs
  5.16/4.69/4.34/3.93）。

一句话：**那 46% 的主体来自 d_model（128→256）和训练预算（35k→125k step），不是 channel
数。死通道确实存在，但它在同等容量下并不有害。**

这也再次印证了整个项目最顽固的教训：**velocity loss 和 image FID 反复指向相反的赢家。
选模型、选超参、报结果，都必须用 image FID。**

下一步：把 d_model × channel 做成立方体，量化容量这条主轴——那才是真正有空间的地方。
