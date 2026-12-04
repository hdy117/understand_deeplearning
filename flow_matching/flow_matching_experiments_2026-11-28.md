# Flow Matching 现状报告（MAE VAE + Transformer + CFG 轮）

更新日期：2026-11-28（CFG 实验为 11-28 当夜完成）  
数据：CIFAR-10，32×32 RGB，训练集 50,000 张，测试集 10,000 张  
设备：NVIDIA GeForce RTX 5080 Laptop GPU  
上游：本报告接续 [experiment_report_2026-11-26.md](./experiment_report_2026-11-26.md)；
前半部分是 11-26～11-27 的 Flow 轮，后半部分（CFG 实验、velocity floor、真正瓶颈分析）
是 11-28 新增。

---

## 结论先行

**VAE 已经到位；velocity loss 已经贴近它的地板；CFG 证明「conditioning 太弱」不是主要瓶颈。**

11-26/11-27 的 Flow 轮把 test velocity MSE 卡在 1.30–1.33，生成图从随机色块进步到「有类别
语义但整体偏软」。11-28 补做了三件事，把「到底哪里不行」拆清楚：

1. **测出了 velocity MSE 的地板。** 目标 $x_1$ 是 VAE posterior sample，本身带随机性，
   即使完美模型也有不可消除的误差。实测平均：常数预测 1.974，**最优线性预测器 1.399**，
   当前模型 1.310。模型在每个 $t$ 都优于线性预测器，但只赢 6%——**1.3 这个数字里绝大部分
   是目标噪声，不是模型缺陷**。逐 channel 看更直接：第 2 个 channel 的模型 loss 是 1.5376，
   它的线性地板是 1.5339，模型在这个纯噪声通道上**什么都没多学到**，而它贡献了总 loss 的
   29%。
2. **CFG 训练 + 引导扫描。** d128 从 epoch 160 续训 40 epoch，10% label dropout。引导尺度
   $w$ 从 0 扫到 4：类别分离度从 0.304 单调升到 0.855（+180%），latent Fréchet 在
   $w\le1.5$ 前基本不变（43.06→43.72），$w\ge2$ 后快速恶化（$w=4$ 时 92.67）。
   **$w\approx1.25\sim1.5$ 是近乎免费的增益区间**：分离度 +23%/+44%，FID 只 +0%/+1.5%。
3. **补测 EMA。** EMA 把 latent Fréchet 从 44.41 降到 **42.62**（−4.0%），而它的 velocity
   MSE 反而略差（1.329392 vs 1.328673）——这是「loss 指标看不出生成质量」的直接实证，也让
   EMA 成为目前单项收益最便宜的改动。

关键数字（同一评估协议：10,000 个 test posterior sample 作参照，每类 1,000 个生成 latent，
50-step Euler，同一随机种子）：

| run | 关键改动 | conditional velocity（逐 t 平均） | latent Fréchet ↓ | inter/intra（image） |
|---|---|---:|---:|---:|
| d128 baseline | — | 1.3121 | 44.41 | 0.310 |
| d128 + CFG 微调（$w=1$） | 10% label dropout | **1.3099** | 43.06 | 0.304 |
| d128 + CFG（$w=1.25$） | 加 guidance | — | 43.08 | **0.372** |
| d128 + CFG（$w=1.5$） | 加 guidance | — | 43.72 | 0.437 |
| d128 + EMA（无 CFG） | weight averaging | — | **42.62** | 0.295 |

> velocity 一列用「21 个 t 点 × 全部 test images」的同一估计器，和前面 `heldout_velocity`
> 的单次抽样口径略有差异（都是 1.31 附近），但两行之间可比。

**最实质的结论：** 加强 conditioning（CFG）能把类别典型特征推出来、把欠散的 marginal 方差
修回 1 附近，但最好的 FID 仍只比 baseline 好 3%，说明**主瓶颈不是 conditioning**。剩下的
问题在模型对 within-class joint structure 的刻画能力、latent 目标本身的噪声、以及 4 个
channel 里有 1 个纯噪声造成的有效 rank 浪费。详见后面的
「Velocity MSE 的地板」与「CFG 实验」两节。

---

## 本轮统一设置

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
| batch size | 256 |
| null_label_prob | 0.1 |
| optimizer | 参数数变化后重建的 AdamW |
| scheduler | 续用 warm restart；epoch 160 正好是新的 40-epoch 周期起点 |
| best train loss | **1.326022**（pre-CFG 1.326609） |
| 耗时 | 约 40 分钟（~50 s/epoch） |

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
4. **FID 的谷底仍在 $w=1$。** guidance 并没有让生成分布更接近真实分布；它只是把「类别
   典型性」和「分布保真度」的 trade-off 显式摆出来。最好的 FID（43.06）也只比 pre-CFG
   好 3%，还不如单纯加 EMA（42.62）。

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

- 3-channel 上的 Flow 还没有训练。预期 loss 数字会从 ~1.31 降到 ~1.23，但**这不是模型
  变好**，而是分母里去掉了纯噪声通道；真正的判据是 latent Fréchet 和视觉是否优于
  43.06 / `guidance_grid_w1.25.png`。
- 2-channel 对照没跑。按 SNR 判断，channel 3 在 4-channel 模型里仍有 1.43 的有效信号，
  减到 2 个大概率会损失重建，不建议作为主线。

---

## 下一步（按证据强度排序）

| 优先级 | 动作 | 状态 | 预期收益 | 理由 |
|---|---|---|---|---|
| 1 | **EMA + CFG 组合** | 各自验证过，未组合 | 中 | EMA 单独 −4.0% FID；CFG 在 $w\approx1.25$ 几乎免费地增加分离度；两者机制正交 |
| 2 | **在 3-channel VAE 上重训 Flow** | VAE 已完成（11-29），Flow 待训 | 中高 | 3-channel VAE 已确认无死通道、重建只降 5–7%；还需 Flow 的 FID 验证 |
| 3 | **增加训练预算** | 未做 | 高但贵 | 200 epoch = 39k steps，公开 CIFAR 结果通常高 10–50 倍；d512 说明容量影响视觉远大于影响 loss |
| 4 | **token-level label 注入** | 未实现 | 中 | CFG 只调全局条件强度；把 class embedding 广播到每个 token 才能约束局部部件 |
| 5 | **decoder-aware perceptual loss（LPIPS/SSIM）** | 可选 | 小到中 | 低权重端点约束；需重新标定，避免 velocity 目标被 decoder 项支配 |

不建议再做的事：

- 继续在 velocity MSE 上做超参搜索——这个指标本身分辨不出好坏（见地板一节）；
- 单纯把 head 数翻倍——已证与 velocity 无关（h4 vs h8 差 0.025%）；
- 在小模型上继续加宽——d512 用 16× 参数只换到 1.5% 的 loss 收益。

具体执行顺序：

1. 用当前 CFG checkpoint 加 EMA 短续训 20–40 epoch，然后 $w\in\{1,1.25,1.5\}$ 扫一遍。
   这是最便宜、确定性最高的一步。
2. 并行做 latent 诊断：对 MAE VAE 的 posterior samples 做 PCA/whitening，确认有效 rank
   是否稳定为 3；删除死通道后重训 Flow，看 FID 和视觉是否同时改善。
3. 训练预算的扩展放在 latent 修好之后——否则只是继续把容量花在噪声通道上。

---

## 产物清单

### 11-28 CFG 轮

- `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200/`
  - `flow_matching_best.pt` / `flow_matching_epoch.pt`：CFG 微调（best loss 1.326022）
  - `guidance_sweep.json` / `.md` / `.png`：引导扫描
  - `guidance_grid_w{0,1,1.25,1.5,2,3,4}.png`：每个 $w$ 的生成网格
  - `velocity_floor.json` / `.md` / `.png`：地板与逐 channel 分解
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

VAE 已经把「图像能不能压成好 latent」答完了；11-28 这一轮把「为什么 Flow 还不够好」拆到了
可执行的程度：**loss 已经贴着地板（1.31 vs 线性 1.40），CFG 证明条件强度不是主瓶颈（最好只降
3%），EMA 证明分布指标比 loss 更诚实（−4.0%）**。下一步最该动的不是模型宽度，而是 latent 的
有效 rank 和训练预算——先把那 25% 的纯噪声维度从目标里拿掉，再谈把细节画出来。
