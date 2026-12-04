---
template: doc
theme: blueprint
title: Flow Matching：从高斯噪声到图像
subtitle: 一份面向大学三年级学生的完整教学：思想、公式、代码路径与实验收益
file: flow-model-guide
lang: zh
source: flow_matching.py · train_flow_matching.py · vae.py · flow_matching_experiments_2026-12-01.md
commit: 410ce0e+dirty
style: 80
---

Flow Matching 不直接学习“如何画一张图片”。它学习一张连续的速度地图：给定当前 latent、时间和类别，它告诉每个点下一小步应该往哪里走。当前项目先用 VAE 把 32×32 图片变成 latent tokens，再用 Transformer 学速度场，最后用 Euler 积分和 VAE decoder 还原图像。

## A 先看地图：这件事到底在解决什么

普通生成模型像是在问：“从噪声直接猜图片，第一步该猜什么？”这个问题太难。Flow Matching 把它改写成很多个小问题：“我已经走到这里，下一小步该往哪里走？”小步问题更容易由神经网络学习。

> **一句话答案：** 训练时给模型看一条从高斯噪声到真实 latent 的直线路径，让它拟合路径速度；生成时从高斯噪声出发，反复调用这个速度模型，把点积分到终点。

:::flow
Noise x0 -> Interpolation xt: choose time t
Target latent x1 -> Interpolation xt: training endpoint
Interpolation xt -> Velocity network: predict direction
Velocity network -> Euler integrator: move one small step
Euler integrator -> Generated latent: repeat until t=1
Generated latent -> VAE decoder: return to pixels
:::

这张图里有两个不同角色。`FlowMatching` 负责“当前位置的速度预测”；训练器负责抽取数据、构造路径、计算 loss 和执行 Euler 积分。代码中的接口证据在 `flow_matching.py:471-486`、`flow_matching.py:673-694` 和 `train_flow_matching.py:273-315`。

| 名词 | 大白话 | 本项目中的对象 |
|---|---|---|
| data space | 人眼看到的图片空间 | 32×32 RGB 图像 |
| latent space | VAE 提供的压缩坐标系 | 4×16×16，展开为 256 个 token |
| vector field | 每个位置的“下一步方向” | $v_\theta(x_t,t,y)$ |
| ODE solver | 按小步走完整条路线 | 50 或 100 步 Euler |
| decoder | 把 latent 翻译回像素 | 冻结的 VAE decoder |

这也解释了为什么要先讲 VAE。Flow 的终点不是图片，而是 VAE 能够理解的 latent；如果这个坐标系丢了空间细节，Flow 再聪明也无法恢复已经删除的信息。

## B 从线性代数开始：一条路径、一支速度、一个 loss

先暂时忘掉神经网络。设起点是标准 Gaussian 噪声 $x_0\sim\mathcal N(0,I)$，终点是真实图片经过 VAE encoder 得到的 latent sample $x_1$。对每个样本随机抽一个 $t\in[0,1]$，定义直线路径：

$$
x_t=(1-t)x_0+t x_1.
$$

对 $t$ 求导，得到整条直线的速度：

$$
\frac{d x_t}{d t}=x_1-x_0.
$$

训练的目标因此很直观：神经网络看到 $x_t$、$t$ 和类别 $y$，预测这根箭头：

$$
\mathcal L(\theta)=
\mathbb E\left[
\left\|v_\theta(x_t,t,y)-(x_1-x_0)\right\|^2
\right].
$$

代码中的 `get_xt_and_xt_dot()` 正是把插值和目标速度写成两行：`flow_matching.py:673-694`。训练循环先编码 $x_1$，再抽 $x_0$ 和 $t$，最后比较预测速度与目标速度：`train_flow_matching.py:273-315`。

### 一个手算例子

只看一维。假设 $x_0=2$，$x_1=8$，取 $t=0.25$：

$$
x_t=0.75\times2+0.25\times8=3.5,
\qquad
\dot x_t=8-2=6.
$$

模型在位置 3.5 时应该输出速度 6。如果它输出 5.2，MSE 惩罚 $(5.2-6)^2=0.64$。真实项目只是把一个数字换成 $256\times4$ 个 latent 坐标，并且让每个样本拥有自己的时间和类别。

这里的“速度”不是物理世界中的米每秒。它是 latent 坐标随连续时间变化的导数。只要把它积起来，终点就会从噪声逐渐靠近数据分布。

### 速度场的三个层次：向量、token、element

先看一个训练样本 $b$。在当前 ds2、4-channel 设置下：

$$
x_0^{(b)},x_1^{(b)},x_t^{(b)},v_\theta^{(b)}
\in\mathbb R^{S\times C},
\qquad S=256,\ C=4.
$$

所以一个样本的速度输出是一个 $256\times4$ 的矩阵。把它摊平以后，它就是一个 $D=256\times4=1024$ 维向量：

$$
\operatorname{vec}\left(v_\theta^{(b)}\right)\in\mathbb R^{1024}.
$$

从几何角度说，模型学习的是 latent 状态空间 $\mathbb R^{1024}$ 上的 vector field。给定一个点 $x_t^{(b)}$、一个时间 $t_b$ 和一个类别 $y_b$，网络返回这个点上的一根 1024 维箭头。

从 token 角度说，同一根大箭头又可以拆成 256 根小箭头：

$$
v_\theta^{(b)}
=
\left[
v_{\theta,1}^{(b)},\ldots,v_{\theta,256}^{(b)}
\right],
\qquad
v_{\theta,s}^{(b)}\in\mathbb R^4.
$$

第 $s$ 个 token 的 4 个数描述这个空间位置的 4 个 latent channel 应该怎样一起变化。它们不是 4 个互不相干的模型；它们只是同一个大向量的 4 个坐标分量。

:::flow
One sample (t, x0, label) -> Interpolate xt: shape 256 x 4
Interpolate xt -> Transformer: all tokens interact
Transformer -> Velocity Vb: shape 256 x 4
Velocity Vb -> Flatten: one vector in R^1024
Flatten -> ODE update: move the whole latent state
:::

### batch 视角：B 个向量并行计算

一个 batch 不是一根把所有样本拼起来的巨大物理箭头。它是 $B$ 个样本的集合：

$$
X_t\in\mathbb R^{B\times256\times4},
\qquad
V_\theta\in\mathbb R^{B\times256\times4}.
$$

第 $b$ 行对应第 $b$ 个样本自己的四元组：

$$
\left(t_b,x_0^{(b)},y_b\right)
\longrightarrow
x_t^{(b)}
\longrightarrow
v_\theta\left(x_t^{(b)},t_b,y_b\right).
$$

每个样本可以有不同的 $t_b$、噪声 $x_0^{(b)}$ 和 label $y_b$。训练代码用 shape 为 $[B,1]$ 的随机时间实现这一点：train_flow_matching.py:282-285。Batch 维只是并行计算维度，样本之间不会在数学上互相组成一根速度箭头。

如果两个样本的时间或类别不同，它们实际上是在同一个网络里查询不同的条件 vector field：

$$
v_\theta(\,\cdot\,,t_1,y_1)
\quad\text{和}\quad
v_\theta(\,\cdot\,,t_2,y_2).
$$

网络参数共享，但查询点和条件可以不同。

### loss 视角：element-by-element 计算，整体向量学习

PyTorch 的 MSE 会把输出和目标的每个坐标逐一相减，再平方并取平均。对一个样本：

$$
\mathcal L_b
=
\frac{1}{SC}
\sum_{s=1}^{S}
\sum_{c=1}^{C}
\left[
v_{\theta,s,c}^{(b)}
-
\left(x_{1,s,c}^{(b)}-x_{0,s,c}^{(b)}\right)
\right]^2.
$$

整个 batch 再对样本求平均：

$$
\mathcal L_{\mathrm{batch}}
=
\frac{1}{B}
\sum_{b=1}^{B}\mathcal L_b.
$$

训练代码把 pred_velocity 和 target_velocity 传给 F.mse_loss：train_flow_matching.py:313-315。这里的 reduction 默认是对 $[B,S,C]$ 的所有元素取 mean。

用一个小矩阵手算。假设一个样本只有 2 个 token、每个 token 2 个 channel：

| 项目 | token 1 | token 2 |
|---|---|---|
| target velocity | $(1,-2)$ | $(0,3)$ |
| predicted velocity | $(0,-1)$ | $(2,2)$ |
| squared error | $(1,1)$ | $(4,1)$ |

四个 element 的平均误差是 $(1+1+4+1)/4=1.75$。Loss 按 element 计算，但模型的输出对象仍是一根完整的向量箭头。

### 最关键的澄清：elementwise loss 不等于 elementwise model

“按 element 算 MSE”很容易让人误以为模型对每个 scalar 独立预测。实际不是这样。输入 adapter 的 Conv2d 会看相邻空间位置；self-attention 会让所有 token 交换信息；AdaLN 会把同一个时间和类别条件送进每个 block。代码中的 attention、MLP 和 modulation 结构见 flow_matching.py:200-285。

因此应该记住三句话：

1. **几何对象：** 一个样本对应 latent 空间中的一个点，速度是这个点上的完整 1024 维向量。
2. **张量实现：** 网络输出 shape 为 $[B,256,4]$，便于批量并行和空间排布。
3. **优化指标：** MSE 对每个坐标分别计算，再把所有坐标和样本平均成一个 scalar loss。

最后一句最重要：模型不是先为每个 element 各自猜一个数，再把数拼成速度场。模型先用整个 $x_t$、时间和类别共同决定一根向量箭头；loss 只是用 elementwise 平均的方式评价这根箭头是否接近目标。

## C 训练循环：每个 batch 里发生了什么

训练循环可以像点名一样读。先拿图片，再把图片变成目标 latent；然后随机造噪声和时间；最后让网络预测箭头。

:::flow
Image batch -> Frozen VAE encoder: produce x1 tokens
x1 tokens -> Sample x0: independent Gaussian noise
Sample x0 -> Linear path: combine with x1 and t
x1 tokens -> Linear path: combine with x0 and t
Linear path -> FlowMatching: predict velocity
FlowMatching -> MSE loss: compare with x1 minus x0
MSE loss -> AdamW: update trainable weights
:::

当前推荐的 ds2 形状是：

| 张量 | 形状 | 它代表什么 |
|---|---:|---|
| image | $[B,3,32,32]$ | 一批 CIFAR-10 图片 |
| VAE latent | $[B,4,16,16]$ | 4 个 latent channel 的空间网格 |
| Flow tokens | $[B,256,4]$ | 256 个位置，每个位置 4 个坐标 |
| $x_0$ | $[B,256,4]$ | Gaussian 起点 |
| $x_1$ | $[B,256,4]$ | VAE posterior sample 终点 |
| $x_t$ | $[B,256,4]$ | 路径上的中间点 |
| predicted velocity | $[B,256,4]$ | 网络输出的箭头 |

VAE 的 `encode_tokens()` 将 `[B,C,H,W]` 变为 `[B,S,C]`，`decode_tokens()` 再执行相反变换，代码在 `vae.py:274-311`。Flow 的公共输入输出也保持这个 latent token 形状，网络内部才把最后一维投影到 `d_model`。

训练时通常冻结 VAE。这样 Flow 的任务是学习一个固定坐标系里的运输规律，而不是同时移动坐标系和运输目标。训练器在 `train_flow_matching.py:113-124` 加载 VAE 并切到 eval 模式。

## D 采样与 ODE：为什么 50 次小步就能生成

训练结束后没有真实图片可以提供 $x_1$。采样从全新的 Gaussian $x_0$ 开始，模型自己反复预测速度：

$$
\frac{d x_t}{d t}=v_\theta(x_t,t,y).
$$

连续 ODE 需要数值求解。Euler 方法把区间切成小格：

$$
x_{k+1}=x_k+\Delta t\,v_\theta(x_k,t_k,y),
\qquad
\Delta t=\frac{1}{N}.
$$

在代码中，采样器建立 Gaussian latent，然后循环调用 `forward_with_guidance()`，每一步执行 `latent = latent + one_step * velocity`，对应 `train_flow_matching.py:425-458`。

:::flow
Start at t=0 -> Predict velocity: use current latent and label
Predict velocity -> Euler update: x plus velocity times delta t
Euler update -> Check t=1?: repeat until final time
Check t=1? -> Decode latent: send final tokens to VAE
:::

采样步数增加只能减少积分误差，不能补回速度场本身没有学到的结构。d512 的 50-step 与 100-step 对照的 image SSIM 是 0.99836，说明当前主要瓶颈在速度场，而不是 Euler 步数。

这是一条很有用的排错顺序：先检查 endpoint、latent 分布和模型容量；确认它们合理后，再讨论 solver。盲目把 50 步加到 500 步，通常只是更慢地走同一张错误的地图。

## E VAE latent：为什么 downsample=2 是最大的单项收益

VAE 做两件事。Encoder 把图像变成一个 Gaussian posterior，decoder 把 latent 还原成图像。训练时使用重参数化：

$$
z=\mu+\sigma\odot\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I).
$$

代码中的 `encode()` 拆出 mean 和 log-variance，`reparameterize()` 加入噪声，`decode()` 把 latent 送回像素，见 `vae.py:219-272`。

### 空间压缩与 token 数

`downsample_factor=2` 表示 32×32 图像变成 16×16 latent grid。`downsample_factor=4` 则只有 8×8 grid。边长只差 2 倍，空间位置却差 4 倍：64 tokens 变成 256 tokens。

:::flow
Image 32x32 -> ds4 latent 8x8: 64 tokens
Image 32x32 -> ds2 latent 16x16: 256 tokens
More tokens -> finer locations: keep edges and parts
Finer locations -> better decoder input: lower reconstruction error
:::

对照实验的数值如下：

| VAE | latent grid | mean MSE ↓ | sample MSE ↓ | sample SSIM ↑ |
|---|---:|---:|---:|---:|
| ds4 / ch4 / big | 8×8 | 0.003598 | 0.005629 | 0.8525 |
| **ds2 / ch4 / big** | **16×16** | **0.001748** | **0.002792** | **0.9333** |

ds2 让 mean MSE 下降 51.4%，让 posterior sample MSE 下降 50.4%。原因不是“模型突然变聪明”，而是每个 token 负责的图像区域更小，边界和局部部件不再过早混在一起。实验记录在 `experiment_report_2026-11-26.md:131-155`。

代价是 attention 更贵。token-pair 数从 $64^2=4096$ 变成 $256^2=65536$，约增加 16 倍。这个代价值得付，因为丢掉的空间位置无法由后面的 Flow 凭空恢复。

### 4-channel 到底有没有用

`channel` 是每个 spatial token 的 latent 坐标数。它不是 Transformer 的 hidden width。当前 4-channel 输入形状是 $[B,256,4]$，而 `d_model` 决定 token 进入 attention 后变成多少维。

在 d128、同样 320 epoch、CFG 和 EMA 的配对实验中，4-channel 的 image FID 全部更低：

| $w$ | ch3 d128 FID ↓ | **ch4 d128 FID ↓** | ch4 改善 |
|---:|---:|---:|---:|
| 1.0 | 5.163 | **4.875** | 5.6% |
| 1.25 | 4.688 | **4.426** | 5.6% |
| 1.5 | 4.337 | **4.088** | 5.7% |
| 2.0 | 3.933 | **3.757** | 4.5% |

这就是“4-channel 在容量不足时约有 5% image FID 收益”的准确含义。它不是说多一个 channel 永远值 5%，而是说在 d128 这种容量紧张的 Flow 中，4-channel 更稳。

当 d_model 提升到 256，收益缩到 0.8–1.4%：

| $w$ | ch3 d256 FID ↓ | **ch4 d256 FID ↓** | ch4 改善 |
|---:|---:|---:|---:|
| 1.0 | 4.159 | **4.124** | 0.8% |
| 1.25 | 3.786 | **3.737** | 1.3% |
| 1.5 | 3.519 | **3.471** | 1.4% |
| 2.0 | 3.264 | **3.235** | 0.9% |

4-channel 的一个维度 SNR 只有 0.0011，几乎是纯噪声。它确实吃掉约 29% 的 velocity loss，但 image FID 没有变坏。合理解释是：容量不足时，多一个坐标给 CFG 外推提供了缓冲空间；容量足够时，这条缓冲空间就不重要。完整 2×2 结论见 `flow_matching_experiments_2026-12-01.md:1192-1256`。

## F Transformer 内部：token 怎样变成速度

每个 latent token 先从 4 维投影到 hidden width。然后加上空间位置编码，再经过多层 self-attention 和 FFN，最后投影回 4 维 velocity。

:::flow
Latent token 4D -> Input adapter: linear or Conv2d
Input adapter -> Hidden token d_model: 128 or 256
Hidden token d_model -> Position embedding: row and column information
Position embedding -> AdaLN Transformer blocks: global attention
AdaLN Transformer blocks -> Output adapter: return to latent width
Output adapter -> Velocity 4D: one arrow per token
:::

代码允许 linear、conv2d 和 conv_concat 输入适配器，构造逻辑在 `flow_matching.py:371-409`。位置编码在 `flow_matching.py:410-420` 选择 1D 或 2D 版本。当前强实验使用 2D position embedding 和 Conv2d adapters。

### 为什么需要位置编码

Self-attention 很擅长比较 token，却不会自动知道 token 来自左上角还是右下角。位置编码给每个 token 一张坐标卡。2D 版本把 row 和 column 的 sinusoidal features 拼起来，代码在 `flow_matching.py:117-194`。

### 为什么 d_model=256 是主杠杆

`d_model` 是每个 token 的内部工作台大小。输入仍然是 3 或 4 个 latent channel，输出也仍然是 3 或 4 个 velocity channel；只是中间的 attention、FFN 和条件调制拥有更多空间表达 joint structure。

| 配置 | 参数量 | FID $w=1$ ↓ | FID $w=2$ ↓ |
|---|---:|---:|---:|
| ch3 / d128 | 3.65M | 5.163 | 3.933 |
| **ch3 / d256** | **14.55M** | **4.159** | **3.264** |
| ch4 / d128 | 3.66M | 4.875 | 3.757 |
| **ch4 / d256** | **14.55M** | **4.124** | **3.235** |

同一个 ch3 VAE 上，d128→d256 带来 17–19% 的 image FID 改善；ch4 上也有 14–16%。它是当前最确定的 Flow 杠杆，参数量约增加 4 倍。d256 仍距离 ch3 VAE ceiling 2.650 有 0.614 的差距，所以它是跨过质量临界点，不是终点。

## G AdaLN-Zero：条件怎样进入每一层

模型需要知道两件事：时间 $t$ 表示“现在走到哪一步”，类别 $y$ 表示“目标是什么”。先把它们编码并拼接：

$$
c(t,y)=\operatorname{MLP}\left([\operatorname{TimeEmbed}(t);\operatorname{LabelEmbed}(y)]\right).
$$

每个 Transformer block 再根据同一个全局条件向量生成六组量：attention 的 shift、scale、gate，以及 FFN 的 shift、scale、gate。核心调制可以写成：

$$
\operatorname{AdaLN}(h;c)=(1+\gamma(c))\operatorname{LN}(h)+\beta(c).
$$

`AdaLN-Zero` 的 Zero 指调制投影从零初始化，因此 block 在训练起点接近 identity。代码明确把最后一层 weight 和 bias 初始化为零，并在 forward 中切出六组 modulation，见 `flow_matching.py:200-285`。

:::flow
Continuous time t -> Time embedding
Class label y -> Label embedding
Time embedding -> Condition MLP
Label embedding -> Condition MLP
Condition MLP -> Every Transformer block: scale shift gate
Every Transformer block -> Velocity: time and class aware
:::

直觉类比是“每一层都收到当前任务说明书”。只在网络入口加入类别，后面的层可能逐渐忘掉；AdaLN 让条件持续改变每层残差分支的强度。

当前所有干净的 Flow 对照都使用 AdaLN-Zero，但没有做“去掉 AdaLN、其余完全相同”的孪生实验。因此它的机制可以解释，单独收益百分比仍不能冒充实验证据。CFG 的正向结果证明条件通路被利用，却不能把全部提升归给 AdaLN。

## H EMA 与 CFG：一个负责稳定，一个负责把类别拧出来

### EMA：训练参数的平滑副本

mini-batch 会让最后一个 checkpoint 带有短期抖动。EMA 维护一个慢速副本：

$$
\theta_{EMA}\leftarrow\beta\theta_{EMA}+(1-\beta)\theta_{step},
\qquad\beta=0.9999.
$$

训练器在 `train_flow_matching.py:94-104` 创建冻结的 EMA 网络，在 `train_flow_matching.py:387-406` 更新它，并优先用 EMA 网络采样。

| 指标 | raw | EMA | 读法 |
|---|---:|---:|---|
| velocity MSE | 1.328673 | 1.329392 | 略差，不代表样本更差 |
| latent Fréchet ↓ | 44.41 | **42.62** | 改善 4.0% |
| generated / real std | 0.9384 | **0.9542** | 方差更接近真实 |

EMA 的教学重点是：训练 loss 衡量“箭头平均误差”，采样质量还受整张速度场的平滑度影响。一个 checkpoint 在 loss 上略好，不代表它的 ODE 轨迹更好。

### CFG：同一个网络学有条件和无条件

训练时以 10% 概率把 label 置为空。代码在 `train_flow_matching.py:291-303` 完成 label dropout，模型用一个 learned null embedding 代表“没有指定类别”，对应 `flow_matching.py:421-432` 和 `flow_matching.py:588-603`。

采样时同时计算 conditional 与 unconditional velocity，再做外推：

$$
v_{CFG}=v_{uncond}+w\left(v_{cond}-v_{uncond}\right).
$$

`w=1` 是普通条件采样，`w=0` 是无条件采样，`w>1` 会沿类别方向继续推。实现位置是 `flow_matching.py:629-671`。

| $w$ | image FID ↓ | image inter/intra ↑ | 直觉 |
|---:|---:|---:|---|
| 1.0 | 6.458 | 0.304 | 普通条件 |
| 1.25 | 6.001 | 0.372 | 类别更清楚，代价小 |
| 2.0 | **5.420** | 0.550 | FID 改善 16.1% |
| 4.0 | 未作最终档 | 0.855 | 过引导，原型化 |

这个 16.1% 不能被称为“纯 CFG 净收益”，因为该 run 同时包含 40 epoch 续训和训练期 label dropout。更稳妥的结论是：CFG 是类别典型性旋钮，不是修复类内细节的魔法按钮。实验报告也显示 latent Fréchet 与 image FID 会给出相反方向，最终选 $w$ 应看 image FID，见 `flow_matching_experiments_2026-12-01.md:516-558`。

## I 把当前实验串起来：先修坐标，再给容量，最后调采样

现在可以把所有改动放回同一条因果链：

:::flow
Downsample 2 -> 16x16 latent grid: preserve spatial information
4 channels -> latent coordinates: safer at d128
AdaLN-Zero -> per-block condition: time and class control
d_model 256 -> wider hidden workspace: learn joint structure
EMA -> smoothed weights: stable sampling field
CFG -> stronger class direction: clearer categories
:::

| 组件 | 当前推荐值 | 它主要解决什么 |
|---|---|---|
| VAE spatial grid | downsample=2，16×16 | 保住位置、边界和局部纹理 |
| latent width | 4 channels | d128 时约 5% FID 优势；d256 时边际约 1% |
| condition | AdaLN-Zero | 每层持续收到时间和类别 |
| hidden width | d_model=256 | 表达空间 joint structure |
| optimizer output | EMA 0.9999 | 平滑速度场 |
| class control | 10% dropout + CFG | 调节类别典型性 |
| solver | Euler，50 steps | 低成本积分 |

当前 2×2 实验的最终排序是：d_model 128→256 带来约 14–19% FID 改善；CFG 在现有复合实验中至少带来 16% 的 image FID 改善，但归因不够干净；4→3 或 3→4 channel 的净效应是 d128 下约 5%，d256 下约 1%。原始数据与交互项见 `flow_matching_experiments_2026-12-01.md:1192-1256`。

最后要把“模型学不会”拆成三类问题：

1. **坐标系问题：** ds4 太粗时，空间细节在 VAE 中已经丢失。
2. **容量问题：** d128 可能无法同时表达多个 token 的 joint structure。
3. **目标与控制问题：** MSE 会偏向条件平均。CFG 能把类别方向推强，却不能自动补出类内部件关系。

因此下一步的合理顺序是继续增加有效训练预算，尝试 d_model=512，加入 token-level label condition，再用 image FID 选择 checkpoint 和 guidance scale。单纯继续压低 velocity loss，或者把 Euler 步数无限增加，都不是当前最有信息量的实验。
