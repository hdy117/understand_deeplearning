# VAE 教学文档：从「采样不出来」到 latent token

> 对象：`flow_matching/vae.py`、`train_vae.py`
> 定位：先把 VAE 的思想和推导讲透，再把本仓库这份实现逐层拆开，最后接上 Flow Matching 的 latent 接口。
> 配套：理论更细的版本见 `../chapter17_variational_autoencoders_notes.md`；训练器结构见 `train_vae_oop_guide.md`；latent 诊断见 `latent_distribution_diagnosis.md`。

---

## 0. 先给地图

### 0.1 四句话

VAE 要解决的是**生成**，不是压缩。普通 autoencoder 把图片压成一个点，重建很好，但 latent space 里没有「分布」这个概念，你随手抽一个点交给 decoder，多半得到噪声。VAE 把每个输入压成**一个 Gaussian 分布**，而不是一个点。它再用一个叫 ELBO 的下界同时要求两件事：抽出的 latent 要能重建原图；分布不许离标准正态太远。训练完之后，encoder 就可以扔掉了：从 $\mathcal N(0,I)$ 抽 $z$，交给 decoder，就是生成。

这个仓库里 VAE 还有第二个身份：它是 Flow Matching 的**坐标系提供者**。32×32 的图先被压成 $8\times8\times8$ 的 latent，再摊平成 64 个 token 喂给 Transformer；生成模型只在 latent 里跑，最后一步才用 VAE decoder 回到像素。

记住一个不变量：

$$
\boxed{\ \text{VAE 训练的是 } p_\theta(x\mid z)\text{ 和 } q_\phi(z\mid x)\text{；采样时只用 } p(z)\,p_\theta(x\mid z)\ }
$$

### 0.2 三条路径，先别混

VAE 的所有「明明重建很好，怎么生成是糊的」都来自把下面三条路径当成同一条。

```mermaid
flowchart LR
    subgraph GEN["Generative model (sampling only)"]
        P["z ~ N(0, I)"] --> D1["Decoder p_theta(x given z)"] --> X1["new image"]
    end
    subgraph INF["Inference model (encoding)"]
        X2["image x"] --> E1["Encoder q_phi(z given x)"] --> Z2["latent z"]
    end
    subgraph TRAIN["Training estimator (one step)"]
        X3["image x"] --> E2["Encoder"] --> MU["mu, logvar"]
        EPS["eps ~ N(0, I)"] --> RP["z = mu + sigma * eps"]
        MU --> RP
        RP --> D2["Decoder"] --> XH["x_hat"]
        XH --> L["loss"]
        X3 --> L
    end
```

| 路径 | 输入 | 输出 | 谁在场 |
|---|---|---|---|
| Generative | $z\sim p(z)$ | $x\sim p_\theta(x\mid z)$ | 只有 decoder |
| Inference | $x$ | $q_\phi(z\mid x)$ | encoder |
| Training | $x$ 与 $\epsilon$ | 一个带噪声的 ELBO 估计 | encoder + decoder |

关键差别：**训练时 latent 是抽出来的，生成时 latent 是从先验抽的**。这两件事的分布必须被 KL 项焊在一起，否则就是两个世界。

### 0.3 同一张图走一遍

拿一张 $32\times32$ 的飞机图，把它写成 $x\in[0,1]^{3\times32\times32}$，一共 3072 个数。仓库里的默认流程是这样：

| 步骤 | 操作 | 形状 | 代码 |
|---|---|---|---|
| 1 | 图片进 encoder | $[B,3,32,32]$ | `vae.py:219` |
| 2 | 四次卷积 block，空间 32→16→8，通道 3→32→64→128→256 | $[B,256,8,8]$ | `vae.py:135-150` |
| 3 | 1×1 conv 输出 $2C$ 个通道，再 `chunk(2)` 成 mean 和 logvar | $[B,C,8,8]$ 各一份 | `vae.py:230-231` |
| 4 | 重参数化采样 $z=\mu+\sigma\odot\epsilon$ | $[B,C,8,8]$ | `vae.py:233-242` |
| 5 | decoder 对称上采样回 32×32，`sigmoid` 压到 $[0,1]$ | $[B,3,32,32]$ | `vae.py:244-260` |
| 6 | 四个 loss 项相加、反传 | 标量 | `vae.py:345-403` |

这里的 $C$ 是 `latent_channels`。最新一轮实验用 $C=8$，于是 latent 是 $8\times8\times8=512$ 个数，相对 3072 个像素是 6:1 的压缩；默认配置用 $C=32$，latent 是 2048 个数，已经很接近 3072 个像素（这是一次有意的「过宽」对照，见 §5.4）。

生成的时候，第 1 步到第 4 步全部消失：

```text
z ~ N(0, I)  →  decoder  →  x
```

**encoder 不在场**。这是理解 VAE 的第一道分水岭。

---

## 1. 压力：普通 autoencoder 到底缺了什么

### 1.1 它学到的是一张映射表，不是分布

普通 AE 的训练目标是

$$
\min_{\phi,\theta}\ \mathbb E_{x\sim p_{\text{data}}}\big\|x-g_\theta(f_\phi(x))\big\|^2 .
$$

它只对**数据流形上的 512 个点**负责。每张训练图对应 latent 空间里的一个点，这些点连起来可能是弯弯曲曲的一小片。两个训练点之间的空间没人管。你从 $\mathcal N(0,I)$ 里抽一个 $z$，它多半落在无人区，decoder 没有见过这种输入，输出就是彩色噪声。

更糟的是 scale：AE 没有任何力量把 latent 的数值范围推到标准正态附近。训练结束后，latent 的均值可能是 3.7，标准差可能是 0.02，先验 $\mathcal N(0,I)$ 的样本对 decoder 来说完全是分布外输入。

### 1.2 生成模型要的是 $p(x)$

生成模型的目标不是「记住训练集」，而是给整个像素空间一个概率密度，让采样有意义：

$$
p_\theta(x)=\int p_\theta(x\mid z)\,p(z)\,dz .
$$

这个式子的意思是：很多不同的 $z$ 都能生成同一张图。要问这张图有多可能，得把所有能生成它的 $z$ 的贡献加起来。离散版就是 mixture of Gaussians——$z$ 是成分编号，$p(x)=\sum_k \lambda_k \mathcal N(x;\mu_k,\sigma_k^2)$。连续版把成分编号换成向量，把每个成分的均值换成神经网络：

```text
discrete mixture:  K Gaussians, means stored in a table
continuous mixture: infinitely many Gaussians, mean = f_theta(z)
```

这就是 latent variable model 的好处：prior 简单、decoder 简单，拼出的 $p(x)$ 却可以很复杂。

### 1.3 卡住的是积分

训练生成模型就是最大似然：

$$
\max_\theta\ \mathbb E_{x\sim p_{\text{data}}}\log p_\theta(x)
=\mathbb E_x \log \int p_\theta(x\mid z)p(z)\,dz .
$$

decoder 一非线性，这个积分就没有闭式；latent 是 512 维，网格穷举是 $10^{512}$ 级别，采样估计的方差又大到没法用。**VAE 的全部数学，就是为了绕开这个积分。**

> 下一节只做一件事：给 $\log p_\theta(x)$ 找一个可算、可采样、可反传的下界。

---

## 2. 推导：ELBO 是从恒等式里长出来的

### 2.1 引入一个「替身」$q_\phi(z\mid x)$

既然真正的 posterior

$$
p_\theta(z\mid x)=\frac{p_\theta(x\mid z)p(z)}{p_\theta(x)}
$$

算不出来（分母就是那个积分），那就训练一个网络 $q_\phi(z\mid x)$ 去近似它。这个网络就是 encoder。

注意它的身份：encoder 是训练时的脚手架。生成模型本身不包含它。它存在的理由只有一个：让下界可算。

### 2.2 三行推导

对任意 $q_\phi(z\mid x)>0$：

$$
\log p_\theta(x)
=\log \int q_\phi(z\mid x)\,\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\,dz
\ \ge\ \int q_\phi(z\mid x)\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\,dz .
$$

中间那步是 Jensen 不等式（$\log$ 是凹函数，把积分搬到 $\log$ 里面只会变小）。右边拆开：

$$
\text{ELBO}(x;\theta,\phi)
=\underbrace{\mathbb E_{q_\phi(z\mid x)}\big[\log p_\theta(x\mid z)\big]}_{\text{reconstruction}}
-\underbrace{\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p(z)\big)}_{\text{regularization}} .
$$

### 2.3 差了多少：gap 是一个 KL

把恒等式写完整：

$$
\log p_\theta(x)
=\text{ELBO}(x;\theta,\phi)
+\mathrm{KL}\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big).
$$

```mermaid
flowchart TB
    LP["log p_theta(x)"] --> E["ELBO = E_q log p(x given z) - KL(q vs prior)"]
    LP --> G["gap = KL(q_phi(z given x) vs p_theta(z given x))"]
    E --> R["reconstruction term"]
    E --> K["KL term"]
```

三件事同时成立：

1. 最大化 ELBO 就是在推高 $\log p_\theta(x)$ 的下界；
2. gap 永远非负，且只有 $q_\phi$ 恰好等于真实 posterior 时才为 0；
3. 所以 VAE 的似然估计**有偏**：优化的是下界，不是似然本身。

### 2.4 两项分别在说什么

**Reconstruction 项**：给定 $x$，从 $q_\phi(z\mid x)$ 抽一个 $z$，问 decoder 在这个 $z$ 下生成 $x$ 的概率有多高。如果 decoder 是固定方差的高斯，这一项就退化成 MSE（推导见 §4.1）。

**KL 项**：encoder 给出的分布不许离先验 $\mathcal N(0,I)$ 太远。它有两个作用，缺一不可：

- 让 latent 空间**规整**：相近的 $z$ 解码出相近的图，采样不会掉进无人区；
- 让「训练时抽的 $z$」和「生成时抽的 $z$」处在同一个分布族里。

如果只有 reconstruction，VAE 会退化成普通 AE（KL 权重→0，posterior 可以任意尖）；如果只有 KL，posterior 会塌成先验，decoder 收到什么 $z$ 都只能输出数据集均值（posterior collapse）。

> 下一节回答一个工程问题：$\mathbb E_{q_\phi}[\cdot]$ 里有采样，梯度怎么回去？

---

## 3. Reparameterization：把随机性搬到一个没有参数的地方

### 3.1 采样为什么挡住梯度

我们要对 $\phi$ 求

$$
\nabla_\phi \mathbb E_{z\sim q_\phi(z\mid x)}[f(z)] .
$$

$z$ 是从一个**由 $\phi$ 决定的分布**里抽出来的，采样操作本身不可导。朴素做法是 score function estimator（REINFORCE）：

$$
\nabla_\phi \mathbb E_q[f(z)]
=\mathbb E_q\big[f(z)\,\nabla_\phi \log q_\phi(z\mid x)\big],
$$

它无偏，但方差极大，在 512 维 latent 上基本不能用。

### 3.2 换一个写法

如果 $q_\phi$ 是重参数化可解的（比如对角高斯），可以把随机性拆出来：

$$
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

现在 $\epsilon$ 的分布和 $\phi$ 无关，随机性被搬到了一个**没有参数**的输入上；$z$ 对 $\mu$ 和 $\sigma$ 都是确定性可导的：

$$
\frac{\partial z}{\partial \mu}=1,\qquad
\frac{\partial z}{\partial \sigma}=\epsilon .
$$

```mermaid
flowchart LR
    X["image x"] --> ENC["Encoder"]
    ENC --> MU["mu"]
    ENC --> LV["logvar"]
    LV --> SIG["sigma = exp(0.5 * logvar)"]
    EPS["eps ~ N(0, I)"] --> Z["z = mu + sigma * eps"]
    MU --> Z
    SIG --> Z
    Z --> DEC["Decoder"] --> L["loss"]
    L -.->|gradient| MU
    L -.->|gradient| SIG
    L -.->|no gradient| EPS
```

本仓库的代码就是这两行：

```python
standard_deviation = torch.exp(0.5 * logvar)
return mean + torch.randn_like(mean) * standard_deviation
```

（`vae.py:241-242`）

### 3.3 数值小例子

设某一维 $\mu=0.5$，$\log\sigma^2=-2.3$，则 $\sigma=e^{-1.15}\approx0.317$。抽到 $\epsilon=-1.2$：

$$
z=0.5+0.317\times(-1.2)\approx 0.120.
$$

反传时，loss 对 $\mu$ 的梯度原样通过；对 $\log\sigma^2$ 的梯度要乘 $\tfrac12\sigma\epsilon$（链式法则：$\partial z/\partial\log\sigma^2=\tfrac12\sigma\epsilon$）。$\epsilon$ 本身不接收梯度——它只是这一次的掷骰子结果。

> 到这里，数学侧已经完整：ELBO 可算、可采样、可反传。下一节把高斯情形写成能直接对代码的闭式。

---

## 4. 高斯情形：把 ELBO 写成能算的式子

### 4.1 Reconstruction：MSE 不是随手选的

设 decoder 输出均值 $\hat x_\theta(z)$，观测模型为固定方差的高斯：

$$
p_\theta(x\mid z)=\mathcal N\big(x;\hat x_\theta(z),\sigma^2 I\big).
$$

取负对数：

$$
-\log p_\theta(x\mid z)
=\frac{1}{2\sigma^2}\|x-\hat x_\theta(z)\|^2+\frac{D}{2}\log(2\pi\sigma^2).
$$

第二项与 $z$ 无关，第一项就是 MSE。所以「用 MSE 当重建 loss」等价于「假设 decoder 是个固定方差的高斯」。$\sigma^2$ 只影响两项之间的相对权重，不影响最优解。

### 4.2 KL：对角高斯对标准正态，有闭式

设 $q_\phi(z\mid x)=\mathcal N(\mu,\operatorname{diag}(\sigma^2))$，$p(z)=\mathcal N(0,I)$，维度为 $J$。逐维算：

$$
\mathrm{KL}\big(\mathcal N(\mu_j,\sigma_j^2)\,\|\,\mathcal N(0,1)\big)
=\frac12\Big(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\Big).
$$

对 $j$ 求和：

$$
\boxed{\ \mathrm{KL}=-\frac12\sum_{j=1}^{J}\Big(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\Big)\ }
$$

代码里 `logvar` 就是 $\log\sigma^2$：

```python
kl_per_batch = -0.5 * (1.0 + logvar - mean.square() - logvar.exp()).sum(
    dim=(1, 2, 3)
)
kl_loss = kl_per_batch.mean()
```

（`vae.py:391-394`）

三个细节，全是坑：

1. **`logvar` 是 $\log\sigma^2$，不是 $\log\sigma$**。所以 $\sigma=e^{0.5\log\sigma^2}$，代码里写成 `torch.exp(0.5 * logvar)`。
2. **sum 不是 mean**。KL 对每个样本的所有 latent 维度求和，再对 batch 取平均。所以它的量级随 latent 维度线性增长——这是 §6.4 量纲陷阱的根源。
3. **`logvar.clamp(-30, 20)`**（`vae.py:231`）。下界防 $\sigma$ 下溢到 0（$\log$ 发散），上界防 AMP 下 `exp` 溢出；对应 $\sigma\in[3.1\times10^{-7},\,2.2\times10^{4}]$。

### 4.3 一个单维读数

如果某一维 $\mu=0,\sigma=1$，KL 是 0；如果 $\mu=0,\sigma=0.1$，KL $=\tfrac12(0.01-1-\log0.01)=\tfrac12(0.01-1+4.605)=1.807$ nats。拆开看：$-\log\sigma^2$ 一项贡献 4.605，乘 $\tfrac12$ 得 2.303；方差项和常数项合起来再减 0.495，最终 1.808。也就是说，**把一维压到 $\sigma=0.1$ 这么尖，要付 1.8 nats 的罚款**。KL 不是免费的「正则」，它是信息成本。

> 数学部分结束。下面进入这份代码：它和你脑中的标准 VAE 有哪些对齐，哪些是工程折中。

---

## 5. 本仓库的 VAE：结构、形状、参数量

### 5.1 配置

`config.py:187-197`：

| 字段 | 默认值 | 最新实验值 | 含义 |
|---|---|---|---|
| `in_channels` | 3 | 3 | RGB |
| `hidden_channels` | `(32, 64, 128, 256)` | 同 | 四个 encoder stage 的通道 |
| `downsample_factor` | 4 | 4 | 32→8 |
| `latent_channels` | 32 | 8 | 1×1 head 输出的通道数 |
| `image_size` | 32 | 32 | 输入边长 |

`latent_channels=None` 是另一种合法配置：不要 1×1 投影，直接把最后一个 stage 的 256 个通道劈成 128+128。这条路径要求末层通道是偶数（`vae.py:103-109`）。它的好处是 head 不引入额外参数，坏处是 latent 宽度被架构绑死。

### 5.2 形状流

```mermaid
flowchart LR
    IMG["image [B,3,32,32]"] --> B1["Block 3 to 32, stride 1"]
    B1 --> S1["[B,32,32,32]"]
    S1 --> B2["Block 32 to 64, stride 2"]
    B2 --> S2["[B,64,16,16]"]
    S2 --> B3["Block 64 to 128, stride 2"]
    B3 --> S3["[B,128,8,8]"]
    S3 --> B4["Block 128 to 256, stride 1"]
    B4 --> S4["[B,256,8,8]"]
    S4 --> H["1x1 conv to 2C"]
    H --> SP["chunk to mu, logvar"]
    SP --> Z["z [B,C,8,8]"]
    Z --> D0["Conv 3x3, C to 256"]
    D0 --> U1["Block 256 to 128"]
    U1 --> U2["Upsample, Block 128 to 64"]
    U2 --> U3["Upsample, Block 64 to 32"]
    U3 --> OUT["Conv 3x3 to 3 + sigmoid"]
    OUT --> O["image [B,3,32,32]"]
```

`encoder_strides = (1, 2, 2, 1)`（`vae.py:129-133`）。第一个 block 用 stride 1：先在原分辨率把通道从 3 提到 32，再下采样。这比「一上来就 stride 2」多保留了浅层纹理，代价是 $32\times32$ 分辨率上多跑一组 3×3 卷积。不过整条 encoder 里最重的是最后一个 block：$8\times8$ 分辨率、128→256→256 通道，约 57M MACs，是第一个 block 的 5 倍多。

decoder 用 `nn.Upsample(scale_factor=2, mode="nearest")` 而不是 `ConvTranspose2d`（`vae.py:190-191`）。原因是转置卷积的棋盘格伪影（checkerboard）在浅层、小图上特别明显；nearest + 3×3 卷积更稳，代价是参数少一点、表达力弱一点。

### 5.3 每个 block 里有什么

```text
Conv3x3 -> GroupNorm(8 groups) -> SiLU -> Conv3x3 -> GroupNorm -> SiLU
```

- **GroupNorm** 而不是 BatchNorm：与 batch size 无关，验证/采样单张图时行为一致；这个仓库训练用 512，但诊断脚本和可视化经常只喂几张。
- **SiLU** 而不是 ReLU：平滑、负半轴有梯度，在小网络上通常更稳。
- 没有 residual：这是一份刻意保持浅的 VAE，编码器和解码器各四个 stage，参数约 178 万。

### 5.4 参数量（实测）

在 `IMG_SIZE=32`、`hidden_channels=(32,64,128,256)`、`downsample=4` 下，直接实例化并数参数：

| `latent_channels` | 参数量 | latent 形状 | token 形状 |
|---|---:|---|---|
| 8 | 1,779,795 | $[B,8,8,8]$ | $[B,64,8]$ |
| 32 | 1,847,427 | $[B,32,8,8]$ | $[B,64,32]$ |

差值 67,632 全部来自两处卷积：encoder 1×1 head 12,336 个，decoder 第一层 3×3 55,296 个。这也说明一件事：**latent 宽度几乎是免费的**，真正贵的是空间分辨率和主干通道。

> 32 通道的 latent 有 2048 个数，比 3072 个像素只小 1.5 倍。它更像「换了个基」，而不是「压缩」。这也是为什么默认配置能重建得很细，却不一定适合生成——latent 太大，Flow 要学的分布维度太高。

### 5.5 接口

`vae.py` 暴露的方法不多，但每个都有明确的所有权：

| 方法 | 输入 | 输出 | 用途 |
|---|---|---|---|
| `encode` | 图片 | `mean, logvar` | 训练、诊断 |
| `reparameterize` | `mean, logvar` | `z` | 训练采样 |
| `decode` | `z` | 图片 | 重建、生成 |
| `forward` | 图片 | `rec, mean, logvar, z` | 训练一步 |
| `encode_tokens` | 图片 | `[B, S, C]` | 给 Flow |
| `decode_tokens` | `[B, S, C]` | 图片 | Flow 采样后的最后一步 |

`encode_tokens` 的 `sample_latent` 开关是整份代码里最容易踩的语义点，§8 单独讲。

---

## 6. Loss：四项拼起来的目标函数

### 6.1 全貌

`vae_loss`（`vae.py:345-403`）返回一个 `VAELossResult`，把每一项都单独暴露出来。总损失是：

$$
\mathcal L
=\underbrace{\mathrm{MSE}}_{\text{pixel}}
+\lambda_{\text{l1}}\mathrm{L1}
+\lambda_{\text{ssim}}\big(1-\mathrm{SSIM}\big)
+\lambda_{\text{lpips}}\mathrm{LPIPS}
+\beta\,\mathrm{KL}.
$$

默认权重（`config.py:211-214`）：$\lambda_{\text{l1}}=0$，$\lambda_{\text{ssim}}=0.1$，$\lambda_{\text{lpips}}=0.1$，$\beta=10^{-4}$。

| 项 | 度量什么 | 梯度性格 | 在 ELBO 里吗 |
|---|---|---|---|
| MSE | 逐像素平方误差 | 偏向条件均值，产生模糊 | 是（高斯 NLL） |
| L1 | 逐像素绝对误差 | 偏向中位数，边缘更锐 | 否（对应 Laplace 似然） |
| $1-\mathrm{SSIM}$ | 亮度/对比度/结构 | 保局部结构 | 否 |
| LPIPS | 冻结 AlexNet 特征距离 | 保感知相似 | 否 |
| KL | posterior 与先验的距离 | 压缩信息 | 是 |

所以这份实现严格说是 **ELBO + perceptual regularizers**，不是纯 ELBO。工程上这很常见：纯高斯似然的 VAE 在 32×32 上会糊得很难看，SSIM/LPIPS 把「看起来对」补回来。

### 6.2 SSIM 这一项

`structural_similarity`（`vae.py:406-493`）用 $11\times11$ 的高斯窗（$\sigma=1.5$）逐通道算：

$$
\mathrm{SSIM}(a,b)
=\frac{(2\mu_a\mu_b+C_1)(2\sigma_{ab}+C_2)}
{(\mu_a^2+\mu_b^2+C_1)(\sigma_a^2+\sigma_b^2+C_2)},
$$

$C_1=0.01^2$，$C_2=0.03^2$。第一项比亮度，第二项比对比度与结构。最后对通道和像素取平均。

代码里有一个细节：validation target 是 float32，AMP reconstruction 可能是 float16。函数开头因此强制 `prediction.float()`（`vae.py:428-429`）。不加这行，SSIM 的方差项在 fp16 下会抖。

### 6.3 LPIPS 这一项

`LPIPSLoss`（`vae.py:26-67`）加载冻结的 AlexNet。它把 $[0,1]$ 图像映射到 $[-1,1]$，再取多层特征的加权距离。它衡量的是「人眼觉得像不像」，不是「像素差多少」。所以它和 MSE 经常打架：MSE 喜欢把纹理抹平，LPIPS 会把纹理拉回来。

注意它要求输入是 3 通道 RGB、形状完全一致，且全程 `requires_grad_(False)`。训练时只反传到 VAE，不会更新 AlexNet。

### 6.4 量纲陷阱：$10^{-4}$ 其实不小

这是这份代码最值得讲的一个数字。用最新一轮 8 通道实验的验证集读数（`outputs_vae_latent8_ds4_kl1e4_ssim01_lpips01_bs512_e200.train.log`，epoch 200）：

| 分量 | 读数 | 乘权重后 |
|---|---:|---:|
| MSE | 0.003666 | 0.003666 |
| $1-\mathrm{SSIM}$ | 0.119159 | 0.011916 |
| LPIPS | 0.034702 | 0.003470 |
| KL（每图求和） | 177.0625 | 0.017706 |
| **total** | | **0.036758** |

四舍五入对得上日志里的 `0.036759`。

KL 权重只有 $10^{-4}$，贡献却占 total loss 的 **48%**。原因是量纲不一致：

- MSE 是**对所有元素取平均**（$3\times32\times32=3072$ 个像素）；
- KL 是**对 512 个 latent 维求和**，再对 batch 平均。

把 MSE 也换算成「每图求和」，得到 $3072\times0.003666=11.26$。于是同一组数有两种读法：

| 读法 | MSE / reconstruction | KL | 谁占主导 |
|---|---:|---:|---|
| 代码里的均值/求和混用 | 0.0191（含 SSIM/LPIPS） | 0.0177 | 五五开 |
| 统一成每图求和（NLL 量纲） | 11.26（仅 MSE） | 177 | 若 $\beta=1$，KL 大 15.7 倍；$\beta=10^{-4}$ 时 KL 只占 0.16% |

结论：**在严格的 ELBO 量纲下，$10^{-4}$ 是个很小的权重；在代码的混用量纲下，它看起来能占一半。** 读 loss 曲线时如果只看 `total`，很容易误判 KL 的强弱。判断 KL 是否过强，要看 KL 的绝对值（每维 nats）和重建质量，而不是看权重的小数点。

### 6.5 真实读数怎么解释

还是这轮 8 通道实验：

- **MSE = 0.003666** → RMSE $=\sqrt{0.003666}=0.0606$，换算到 0–255 是 **15.4/255**。这是「平均每个像素差 15 个灰阶」，肉眼能看出柔和，但结构在。
- **SSIM loss = 0.1192** → SSIM ≈ **0.881**。0.88 在 32×32 上算健康；低于 0.75 通常意味着 latent 太窄或 KL 太强。
- **LPIPS = 0.0347** → 感知距离很小，说明纹理没有被完全抹平。
- **KL = 177.06** → 每维 $177.06/512=0.346$ nats。如果每维接近 0，说明 posterior 塌成先验；0.35 说明每一维还在携带信息，但离先验不算远。

再看训练过程：epoch 1 的 KL 是 94.7，epoch 200 是 177.1。KL **上升**是正常的：训练早期 encoder 输出接近先验（KL 小），随着重建变准，posterior 逐渐变尖、均值分离，KL 才涨上去。KL 单调下降反而要怀疑 collapse。

### 6.6 KL 权重怎么选

这个仓库试过 $10^{-4}$ 和 $10^{-5}$ 两档（看输出目录名 `kl1e4` / `kl1e5`）。规律很直接：

- $\beta$ 太大 → posterior 被压向先验 → decoder 拿不到足够信息 → 重建糊、latent 学不到东西（posterior collapse）；
- $\beta$ 太小 → posterior 可以任意尖 → latent 空间不规整 → Flow/采样在无人区解码；
- 中间那档没有理论公式，只能看两个读数：**重建指标**和**每维 KL**。

一个实用的判断顺序：

```text
1. 先看重建图：结构对不对？
2. 再看 KL/dim：是否 < 0.05（可能 collapse）或 > 1.0（可能过松）？
3. 最后看 latent 统计：每个 channel 的 std 是否被压扁？
```

> 下一节把上面所有东西放回训练循环，走一个 batch。

---

## 7. 一个 batch 的训练走读

### 7.1 控制流

```mermaid
flowchart TB
    A["batch images [512,3,32,32] on CUDA"] --> B["forward(sample_latent=True)"]
    B --> C["autocast fp16: encode -> mu, logvar -> z -> decode"]
    C --> D["vae_loss: MSE + 0.1*SSIM + 0.1*LPIPS + 1e-4*KL"]
    D --> E["scaler.scale(loss).backward()"]
    E --> F["scaler.unscale_(optimizer)"]
    F --> G["clip_grad_norm_(params, 1.0)"]
    G --> H["scaler.step(optimizer); scaler.update()"]
    H --> I["next batch"]
    I --> J["epoch end: evaluate with posterior mean"]
    J --> K["scheduler.step(); save best/latest"]
```

对应代码：

| 阶段 | 位置 |
|---|---|
| 优化器 AdamW（lr $2\times10^{-4}$，wd $10^{-4}$） | `train_vae.py:105-109` |
| CosineAnnealing 到 200 epoch | `train_vae.py:110-114` |
| AMP + GradScaler | `train_vae.py:116-119` |
| 训练一个 epoch | `train_vae.py:174-221` |
| 验证 | `train_vae.py:223-264` |
| 梯度裁剪 1.0 | `train_vae.py:199` |

### 7.2 训练采样，验证取均值

这是刻意的非对称：

```python
output = self.forward(images, sample_latent=True)    # train
output = self.forward(batch,  sample_latent=False)   # eval
```

（`train_vae.py:193`、`train_vae.py:238`）

- **训练用采样**：随机性是模型的一部分，梯度要经过 $\epsilon$ 这条路径；只用均值会让 encoder 学不到方差。
- **验证用均值**：每次采样都会让 loss 和重建图抖动，无法比较 epoch；用 posterior mean 是确定性的，适合做模型选择。

代价是：**验证指标会略微乐观**。用均值重建相当于去掉了 latent 噪声，而部署/生成时拿到的是带噪声的 $z$。这个偏差在 $\sigma$ 小的维度上可以忽略，在早期训练或 KL 很小时不能忽略。

### 7.3 学习率与调度

日志里 epoch 1 的 lr 是 $2\times10^{-4}$，epoch 200 是 $1.23\times10^{-8}$——cosine 退火到底。200 epoch、batch 512、5 万张图，约 97 个 step/epoch，总共不到 2 万步。这个规模下 cosine 比 step decay 稳，不需要 warmup。

### 7.4 一个 epoch 的产物

- `vae_latest.pt` / `vae_best.pt`：checkpoint 里存 `model`、`optimizer`、`vae_config`、`image_size`、loss 权重、epoch、best loss（`train_vae.py:296-320`）。`VAE.from_checkpoint` 靠这些字段重建架构，所以**改配置后旧 checkpoint 仍然能载入**。
- `best_reconstruction.png` / `latest_reconstruction.png`：验证集第一个 batch 的原图与重建对照。
- 日志：每一项 loss 分开打印，方便判断是哪一项在动。

---

## 8. 从 VAE 到 Flow：latent token 接口

### 8.1 为什么要摊平

Flow Transformer 是 1D 序列模型，它要的是 $[B,S,C]$：$S$ 个位置，每个位置 $C$ 维。VAE 的 latent 是 $[B,C,8,8]$。转换只有两步：

```mermaid
flowchart LR
    A["latent [B,C,8,8]"] --> B["flatten(dim=2) -> [B,C,64]"]
    B --> C["transpose(1,2) -> [B,64,C]"]
    C --> D["Flow Transformer"]
    D --> E["[B,64,C]"]
    E --> F["transpose -> [B,C,64]"]
    F --> G["reshape -> [B,C,8,8]"]
    G --> H["VAE decoder"]
```

展开顺序是行优先：位置 $i$ 对应 $\text{row}=\lfloor i/8\rfloor$，$\text{col}=i\bmod 8$。所以 token 0 是左上角，token 7 是第一行最右，token 63 是右下角。Flow 模型额外加 1D 位置编码，并不知道二维结构——它只看到 64 个带顺序的向量。

### 8.2 `sample_latent` 的语义

`encode_tokens(images, sample_latent=False)`（`vae.py:274-290`）默认返回 **posterior mean**，不是采样值。这个默认值有历史原因：早期实验用均值，checkpoint 兼容性要求保留。

但生成模型训练时应该传 `True`：

```python
latent_batch = self.vae.encode_tokens(
    img_batch,
    sample_latent=self.train_cfg.sample_latent,
)
```

（`train_flow_matching.py:209-212`）

原因是一条分布匹配的论证：

- VAE 训练时，decoder 见到的 $z$ 是 $\mu+\sigma\odot\epsilon$，分布是 $q_\phi(z\mid x)$；
- 如果 Flow 只在 $\mu$ 上训练，它学到的目标分布是「每个 $x$ 对应一个点」，而 decoder 实际消费的是「每个 $x$ 对应一团云」；
- 结果：Flow 生成的 latent 会集中在真实 latent 云的中心，方差偏小。这与诊断报告里 `std_ratio` 0.85–0.94 的 under-dispersion 一致。如果那一轮 Flow 也用均值训练，效应会更明显。

所以新实验的输出目录里带 `sampled` 后缀，表示 `sample_latent=True`。这是一个**接口契约**，不是超参数：VAE 怎么训练，Flow 就得怎么读。

### 8.3 两段式生成

```mermaid
flowchart LR
    subgraph S1["Stage 1: VAE (trained once)"]
        I["image"] --> E["Encoder q_phi"] --> ZR["real latent"]
        ZR --> D["Decoder p_theta"] --> R["reconstruction"]
    end
    subgraph S2["Stage 2: Flow Matching"]
        N["noise z0 ~ N(0,I)"] --> F["Flow model v_theta(z,t,c)"] --> ZG["generated latent"]
        ZG --> D2["frozen VAE decoder"] --> G["generated image"]
    end
    ZR -.->|training target| F
```

VAE 自己其实也能生成：$z\sim\mathcal N(0,I)\to$ decoder。但在这套系统里，生成交给 Flow，VAE 只负责两件事：

1. 提供一个**低维、规整、可解码**的坐标系；
2. 提供 encoder，把训练图映射进去。

这是一个有意的分工。VAE 的 prior 只保证 latent 大致落在 $\mathcal N(0,I)$ 附近，并不保证 decoder 对整个先验支撑集都解码得好；Flow 要学**真实 latent 分布**，把采样点送到 decoder 熟悉的区域。

### 8.4 一个容易忽略的细节：`decode_tokens` 的 reshape

`decode_tokens` 先 `transpose(1,2)` 再 `reshape(B,C,8,8)`（`vae.py:305-310`）。它要求 token 顺序和 `encode_tokens` 完全一致。如果哪一天你把 token 顺序改成列优先，encoder 和 decoder 必须同时改，否则 Flow 学到的位置编码会和图像空间错位。这类 bug 不会报错，只会让生成图出现莫名的空间错位。

---

## 9. 怎么判断 VAE 训好了

### 9.1 四个读数

| 读数 | 经验健康区间（32×32 CIFAR 类） | 说明 |
|---|---|---|
| 重建图 | 结构、颜色、类别可辨 | 最直接，但别只看 best batch |
| MSE / RMSE | RMSE < 0.08（约 20/255） | 太低反而要怀疑过拟合或 KL 失效 |
| SSIM | > 0.80 | 低于 0.75 通常 latent 太窄 |
| LPIPS | < 0.08 | 感知质量 |
| KL/dim | 0.05 – 1.0 nats | 接近 0 = collapse；远大于 1 = 太松 |

### 9.2 三个陷阱

**陷阱一：重建好 ≠ 生成好。**
decoder 只在 posterior 的支撑集上被训练过。如果 Flow 采样到了支撑集外，decoder 仍然会输出一张「看起来像图」的东西，但细节会偏平均。诊断报告里的 round-trip 检查就是为此设计的：

$$
z \xrightarrow{D} D(z) \xrightarrow{E} E(D(z)),
\qquad
\epsilon_{\text{rt}}=\|E(D(z))-z\|_2 .
$$

真实 latent 的 round-trip 是 VAE 自身的不可逆误差（当前报告约 0.089–0.092）；生成 latent 的 round-trip 如果明显更高（约 0.099–0.111），说明 Flow 输出偏离了 decoder 熟悉的流形。

**陷阱二：KL 越小越「干净」。**
KL 小意味着 posterior 接近先验，采样容易，但 decoder 拿不到信息，重建会糊。KL 大意味着信息多，但 latent 空间不规整。这是一个 rate–distortion 权衡，没有免费的一端。

**陷阱三：验证 loss 用均值算，部署时用采样。**
见 §7.2。判断真实可用性时，至少跑一次 `sample_latent=True` 的验证，比较两者的重建差距。

### 9.3 本仓库已有的诊断证据

`latent_distribution_diagnosis.md` 对 32 通道 VAE + Flow 做过一次逐类诊断（每类 64 个样本）：

- 生成 latent 的均值与真实 latent 很接近（平均 $|\Delta\mu|$ 在 0.003–0.009）；
- 但标准差只有真实值的 **85%–94%**（`std_ratio` < 1）——典型的 under-dispersion；
- generated round-trip 普遍高于 real round-trip，差距 0.007–0.020。

这三条合起来说明：Flow 学会了「中心在哪」，没学会「铺多开」。旧实验默认用 posterior mean 训练 Flow，目录名里没有 `sampled`。如果这一轮也是这样，方差偏小会进一步被放大：Flow 要逼近的目标分布本身，就比 decoder 实际消费的分布窄。修复顺序应该是先提高 VAE 的可重建细节和 latent 规整性，再考虑 whitening / learned prior，最后才是更大的 Flow backbone。单纯增加 Euler steps 不会把丢掉的方差补回来。

### 9.4 全部 latent channel 参与 Flow

当前 Flow 路线不再对 latent channel 做 mask 或 restriction。训练、采样和 decoder 都使用完整的 latent tensor；这样每个 channel 都可以参与运输，避免诊断用的 channel 筛选意外改变生成坐标系。

---

## 10. 常见误区 FAQ

**Q1：VAE 就是 autoencoder 加噪声？**
不是。给输入加噪声的 AE 只是在做去噪训练；VAE 的关键是**用 KL 把 encoder 的分布焊到先验上**，并用重参数化让「采样」可反传。噪声是手段，分布匹配才是目的。

**Q2：KL 是正则化项，越小越好？**
它是 ELBO 的组成部分，不是外挂的 regularizer。太小 → latent 不规整、采样不可用；太大 → 信息被压没。要看每维 nats，不要看权重的小数点。

**Q3：为什么 VAE 的重建总是比 AE 糊？**
两个原因叠加：(1) 高斯/MSE 的最优解是条件均值，多峰细节会被平均掉；(2) KL 强迫 posterior 覆盖一片区域，decoder 必须对区域内的所有 $z$ 都给出合理输出，相当于在 latent 上做了平滑。SSIM/LPIPS 能缓解，但不能根除。

**Q4：`logvar` 到底是 $\log\sigma$ 还是 $\log\sigma^2$？**
$\log\sigma^2$。所以 $\sigma=\exp(0.5\log\sigma^2)$，KL 里用的是 $\log\sigma^2$ 本身。把这两个搞混，$\sigma$ 会差一个平方，训练会以很奇怪的方式失败。

**Q5：latent 越小越好吗？**
不是。latent 太小，重建上限低，Flow 也学不到细节；latent 太大（比如 32 通道、2048 维），分布维度高，生成模型难学。这个仓库的 8 通道实验就是在往「够用就好」的方向调。

**Q6：生成时应该用 $\mu$ 还是 $z=\mu+\sigma\epsilon$？**
训练生成模型时用 $z$（与 VAE 训练分布一致）；做重建展示、诊断对齐时可以用 $\mu$（去掉随机性，便于比较）。两者不能混用。

**Q7：为什么先验一定是 $\mathcal N(0,I)$？**
因为它采样便宜、KL 有闭式、各维独立。也可以用 learned prior、flow prior、mixture prior，但那就多了一个要训练的网络，且 KL 可能失去闭式。VAE 的「标准配置」是工程折中，不是理论必然。

**Q8：VAE 能不能替代 GAN / diffusion？**
它是 likelihood-based，训练稳、有 encoder、latent 可解释；代价是样本偏模糊、似然是下界。现在的常见做法是把它当**第一段压缩器**（本仓库就是），生成交给 Flow/Diffusion。

---

## 11. 自测

先自己写，再看答案。

**1.** 写出 $\log p_\theta(x)$ 与 ELBO 的恒等式，并指出 gap 是什么。

**2.** 若某一维 $\mu=0.3$，$\log\sigma^2=-1.0$，求这一维的 KL。

**3.** 为什么 `kl_weight=1e-4` 在代码的 loss 里仍然可能占一半？给出量纲上的解释。

**4.** `encode_tokens` 的输入是 $[B,3,32,32]$、`latent_channels=8`，输出形状是什么？把 64 个 token 的第 0 个和第 63 个分别对应到图像的哪个位置？

**5.** 训练时 `sample_latent=True`、验证时 `False`，各自的原因是什么？这会带来什么偏差？

**6.** 如果 KL 在训练中迅速掉到接近 0，重建图变成模糊的类别平均，最可能发生了什么？给出两条排查/修复方向。

---

### 答案

**1.** $\log p_\theta(x)=\mathrm{ELBO}+\mathrm{KL}(q_\phi(z\mid x)\|p_\theta(z\mid x))$，其中 $\mathrm{ELBO}=\mathbb E_q[\log p_\theta(x\mid z)]-\mathrm{KL}(q_\phi(z\mid x)\|p(z))$。gap 是近似 posterior 与真实 posterior 的 KL。

**2.** $\mathrm{KL}=\tfrac12(\mu^2+\sigma^2-1-\log\sigma^2)=\tfrac12(0.09+0.3679-1+1.0)=0.2289$ nats。

**3.** MSE 对 3072 个元素取平均，KL 对 512 个 latent 维求和。把 MSE 换成「每图求和」要乘 3072，所以 KL 的相对权重被整体放大 3072 倍；$\beta=10^{-4}$ 相当于 NLL 量纲下的 0.307。另一方面，KL 的绝对值约 177 nats，而每图 MSE 的和只有约 11.26，两者相差 15.7 倍。两件事叠加，$10^{-4}$ 乘出来仍有 0.0177，和重建项 0.0191 同量级。

**4.** $[B,64,8]$。第 0 个 token 是左上角 $(0,0)$，第 63 个是右下角 $(7,7)$；位置 $i$ 对应 $(\lfloor i/8\rfloor, i\bmod 8)$。

**5.** 训练用采样是为了让 encoder 学到方差、让 decoder 见过带噪声的 $z$；验证用均值是为了去掉随机抖动、可比较 epoch。偏差是验证指标偏乐观，因为部署时拿到的是带噪声的 latent。

**6.** Posterior collapse：KL 项把 $q_\phi$ 压成了先验，decoder 忽略 $z$。排查方向：(a) 降 $\beta$ 或做 KL warm-up（先小后大）；(b) 检查 decoder 容量和重建 loss 权重，确认不是重建本身太弱；(c) 看每维 KL，找出塌掉的维度；(d) 必要时用 free bits 给每维 KL 设下限。

---

## 12. 一页纸

```text
问题：p(x) = ∫ p(x|z) p(z) dz 积不出来
手段：引入 q(z|x)，Jensen 得到 ELBO
      ELBO = E_q[log p(x|z)] - KL(q(z|x) || p(z))
      gap  = KL(q(z|x) || p(z|x))
采样：z = mu + sigma * eps，eps ~ N(0,I)，梯度走 mu/sigma
闭式：KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
本仓库：
  32x32x3 --encoder--> 8x8xC --1x1 head--> mu, logvar
  z --decoder--> 32x32x3 (sigmoid)
  loss = MSE + 0.1*(1-SSIM) + 0.1*LPIPS + 1e-4*KL
  真实读数：MSE 0.00367 / SSIM 0.881 / LPIPS 0.035 / KL 177 (0.35 nats/dim)
接口：encode_tokens -> [B,64,C]；decode_tokens <- [B,64,C]
生成：z ~ N(0,I) -> Flow -> latent -> frozen decoder -> image
```

三句话收尾：

1. **VAE 训练的是分布，不是点**；encoder 只是训练时的脚手架。
2. **KL 是信息成本，不是免费正则**；它的量级由 latent 维度和归一化方式决定。
3. **重建好不等于生成好**；decoder 只对它见过的 latent 区域负责，生成模型的工作是把采样点送进那个区域。

---

## 13. 代码索引

| 主题 | 位置 |
|---|---|
| VAE 主体 | `vae.py:82-342` |
| encoder 构建 | `vae.py:135-150` |
| decoder 构建 | `vae.py:152-178` |
| block（Conv-GN-SiLU ×2） | `vae.py:180-217` |
| `encode` / `reparameterize` / `decode` | `vae.py:219-260` |
| `encode_tokens` / `decode_tokens` | `vae.py:274-311` |
| `vae_loss` | `vae.py:345-403` |
| KL 闭式 | `vae.py:391-394` |
| SSIM | `vae.py:406-493` |
| LPIPS | `vae.py:26-67` |
| 配置 | `config.py:187-221` |
| 训练器 | `train_vae.py:48-377` |
| 一个 batch 的 loss | `train_vae.py:153-172` |
| 训练/验证的非对称采样 | `train_vae.py:193`、`train_vae.py:238` |
| Flow 读取 latent | `train_flow_matching.py:209-212` |
| active channel 掩码 | `train_flow_matching.py:245-247` |

### 数字出处

| 数字 | 来源 |
|---|---|
| MSE 0.003666 / SSIM loss 0.119159 / LPIPS 0.034702 / KL 177.0625 | `outputs_vae_latent8_ds4_kl1e4_ssim01_lpips01_bs512_e200.train.log` epoch 200 |
| 参数量 1,779,795 / 1,847,427 | 本地实例化 `VAE` 后统计 |
| std-ratio 0.85–0.94、round-trip 0.089–0.111 | `latent_distribution_diagnosis.md`（latent32，64 样本/类） |

> 建议的下一步实验：固定其他项，只扫 $\beta\in\{1e-4,3e-4,1e-3\}$，每个设置记录「KL/dim + SSIM + LPIPS + 一次 `sample_latent=True` 的验证重建」。这四个数放在一张表里，比任何单看 loss 的判断都可靠。
