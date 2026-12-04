# Latent 分布怎么看：从 Flow Matching 理论到本实验诊断

latent Flow 的图像效果，不能只看最后生成的 PNG。完整链路是：

$$
x \xrightarrow{E} z_{\text{real}}
\xrightarrow{\text{Flow Matching}}
z_{\text{gen}}
\xrightarrow{D} \hat{x}.
$$

其中 $E$ 是 VAE encoder，$D$ 是 VAE decoder。生成图变软，可能来自三个不同位置：VAE 没有把细节写进 latent，Flow 没有覆盖真实 latent 分布，或者生成的 latent 已经离开 decoder 熟悉的区域。要分清这三种情况，必须同时看 latent 的边缘统计、联合结构和 decoder round-trip。

本文先用理论把这条链路走一遍，再读取本项目的诊断产物。当前实验数据来自 CIFAR-10、32×32 RGB、ds4 VAE、32 个 latent channels 和 8×8 latent grid；对应的完整实验报告是 [`experiment_report_2026-11-26.md`](./experiment_report_2026-11-26.md)。

## 1. Flow Matching 到底在 latent space 里学什么

VAE 把图片压缩成空间 latent：

$$
z=E(x)\in\mathbb{R}^{C\times H_z\times W_z}.
$$

本实验中，$C=32$、$H_z=W_z=8$。训练代码把它展平为 64 个 token，每个 token 有 32 个 channel：

$$
z\in\mathbb{R}^{64\times32}.
$$

Flow Matching 另外采样一个高斯源点：

$$
x_0\sim\mathcal{N}(0,I).
$$

这里的记号需要展开理解。当前每个样本的 latent 形状是 $64\times32$，展平后是 2048 维向量，因此严格写法是：

$$
\operatorname{vec}(x_0)
\sim
\mathcal{N}(0,I_{2048}).
$$

它等价于每个 element 独立采样：

$$
x_{0,j}\sim\mathcal{N}(0,1),
\qquad
\operatorname{Cov}(x_{0,i},x_{0,j})=0\quad(i\ne j).
$$

所以，$x_0\sim\mathcal{N}(0,I)$ 不是说整个 tensor 的数值只有一个标准 Gaussian，也不是说 tensor 的长度服从 $\mathcal{N}(0,1)$；它表示**整个展平后的 tensor 是一次 2048 维标准多元 Gaussian 采样**。代码中的

```python
x0 = torch.randn_like(x1)
```

正是对每个 batch、token 和 channel element 独立采样。向量长度则满足：

$$
\|x_0\|_2^2\sim\chi^2_{2048},
\qquad
\mathbb{E}[\|x_0\|_2]\approx\sqrt{2048}.
$$

换一种更直接的说法：**是的，每个 element 都是一次独立的 $\mathcal{N}(0,1)$ 抽样**。例如，如果 `x1.shape == [2, 3]`，那么 `torch.randn_like(x1)` 会得到 6 个相互独立的随机数：

```text
x0[0, 0] ~ N(0, 1)    x0[0, 1] ~ N(0, 1)    x0[0, 2] ~ N(0, 1)
x0[1, 0] ~ N(0, 1)    x0[1, 1] ~ N(0, 1)    x0[1, 2] ~ N(0, 1)
```

在当前实验中，`[B,64,32]` 的每个 batch item 都包含一个 2048 维向量，因此可以同时用下面两句话描述同一件事：

| 观察层级 | 数学表达 | 直观含义 |
|---|---|---|
| 单个 element | $x_0[b,s,c]\sim\mathcal{N}(0,1)$ | 一个标量，一次标准 Gaussian 抽样 |
| 单个样本 | $\operatorname{vec}(x_0[b])\sim\mathcal{N}(0,I_{2048})$ | 2048 个相互独立的 Gaussian element 组成一个 vector |
| 整个 batch | $B$ 个独立的 2048 维 vector | `torch.randn_like` 同时生成一批 Gaussian 样本 |

因此，“每个 element 独立采样”和“整个 vector 服从 $\mathcal{N}(0,I)$”并不矛盾：前一句描述生成方式，后一句描述这些 element 合在一起后的联合分布。

目标 latent $x_1$ 不需要、也通常不会保持这种独立 Gaussian 结构。逐 channel 标准化只能让单个 channel 的均值和方差更规整，不能消除 channel 之间或空间 token 之间的相关性。Flow Matching 学的正是从独立的 Gaussian 源点 $x_0$ 到带有空间结构和 channel 相关性的目标 latent $x_1$ 的运输过程。

然后用直线概率路径连接源点和真实 latent：

$$
x_t=(1-t)x_0+t x_1,
\qquad
u^\star=x_1-x_0,
$$

其中 $x_1$ 是经过标准化的真实 VAE latent。模型学习速度场：

$$
v_\theta(x_t,t,y)\approx u^\star,
$$

训练目标是：

$$
\mathcal{L}_{\text{FM}}
=
\mathbb{E}_{x_0,x_1,t,y}
\left[
\left\|v_\theta(x_t,t,y)-(x_1-x_0)\right\|_2^2
\right].
$$

采样时从新的高斯噪声出发，用 Euler 积分：

$$
x_{t+\Delta t}
=x_t+\Delta t\,v_\theta(x_t,t,y).
$$

最后反标准化并交给 decoder：

$$
\hat{x}=D(\hat{z}_1).
$$

这里有一个关键条件：Flow 学到的 $p_\theta(z\mid y)$ 必须既接近真实 encoder 分布，又落在 decoder 能稳定解释的 latent 区域内。只看 velocity MSE，无法验证这两个条件。

## 2. 一张图看懂诊断链路

```mermaid
flowchart LR
    IMG["Real images"] --> ENC["VAE encoder"]
    ENC --> REAL["Real latent z_real"]
    NOISE["Gaussian noise x0"] --> FLOW["Conditional Flow"]
    FLOW --> GEN["Generated latent z_gen"]
    REAL --> MARG["Marginal statistics"]
    GEN --> MARG
    REAL --> JOINT["Joint covariance / PCA"]
    GEN --> JOINT
    GEN --> DEC["VAE decoder"]
    DEC --> REENC["VAE encoder"]
    REENC --> RT["Round-trip error"]
```

这张图对应三个问题：每个 channel 的数值范围是否相似，channel 与空间位置的联合关系是否相似，生成 latent 是否能被 VAE 编码器和 decoder 互相还原。

## 3. 第一层：看每个 channel 的边缘分布

先把尺寸和展开方式固定下来。原始图片经过 VAE encoder 后，张量形状是：

$$
\text{image}:[B,3,32,32]
\xrightarrow{E}
\text{latent map}:[B,32,8,8].
$$

这里的 32 是 latent channel 数，$8\times8$ 是空间网格。`encode_tokens()` 使用

```python
mean.flatten(start_dim=2).transpose(1, 2)
```

把 `[B,32,8,8]` 变成 Flow 使用的 `[B,64,32]`：

1. `flatten(start_dim=2)` 把空间维度 `8×8` 按行优先展开成 64 个位置，得到 `[B,32,64]`；
2. `transpose(1, 2)` 交换 channel 和位置，得到 `[B,64,32]`；
3. 第二维是 token/空间位置，第三维是每个 token 的 32 个 channel。

展开顺序可以写成：

$$
i=0,1,\ldots,63,
\qquad
\text{row}=\lfloor i/8\rfloor,
\qquad
\text{col}=i\bmod 8.
$$

解码时执行相反操作。`decode_tokens()` 把 `[B,64,32]` 先转回 `[B,32,64]`，再 reshape 成 `[B,32,8,8]`，最后交给 VAE decoder。

统计脚本还会再做一次展开。它把 `[B,64,32]` reshape 成 `[B×64,32]`：

$$
\underbrace{[B,64,32]}_{\text{样本} \times \text{token} \times \text{channel}}
\longrightarrow
\underbrace{[B\cdot64,32]}_{\text{每一行是一个 token observation}}.
$$

这样计算出来的 `mean`、`std` 和分位数，是“该类别所有样本、所有空间 token 汇总后，每个 channel 的总体分布”。它适合回答 channel 的整体尺度是否匹配，但会把不同空间位置混在一起；因此报告另外保存 `token_channel_*` 和 `token_*` 字段，用来查看每个 8×8 token 的局部差异。

把 token 和样本维度展开后，对每个 channel 比较真实 latent 与生成 latent 的均值、标准差和分位数：

$$
\Delta_\mu=|\mu_{\text{gen}}-\mu_{\text{real}}|,
\qquad
r_\sigma=
\frac{\sigma_{\text{gen}}}{\sigma_{\text{real}}}.
$$

| 指标 | 它回答的问题 | 读法 |
|---|---|---|
| `mean_abs_error` | 生成中心是否偏移 | 越接近 0 越好 |
| `std_ratio` | 生成变化范围是否足够 | 接近 1 最好；明显小于 1 表示方差收缩 |
| `q10 / median / q90` | 尾部和中位数是否相似 | 三个分位点都接近才算形状相似 |
| `outside_real_3sigma` | 是否出现大量越界样本 | 只能做粗筛，不能代替联合分布检查 |

表里的 `real round-trip` 和 `generated round-trip` 不是像素空间的重建误差，也不是把生成图和某张真实图逐像素比较。它们检查的是 latent 能否被当前 VAE 的 decoder 和 encoder 互相解释。

对任意 latent $z$，诊断脚本计算：

$$
z
\xrightarrow{D}
D(z)
\xrightarrow{E}
E(D(z)),
$$

然后计算 latent 空间中的 RMSE：

$$
\operatorname{RT\text{-}RMSE}(z)
=
\sqrt{
\operatorname{mean}
\left[
\left(E(D(z))-z\right)^2
\right]
}.
$$

两列的输入不同，但计算过程完全相同：

| 列名 | 输入 latent | 它测量什么 |
|---|---|---|
| `real round-trip` | 真实图片经过 VAE encoder 得到的 $z_{\text{real}}$ | VAE 自己的不可逆误差和 decoder 基线 |
| `generated round-trip` | Flow 采样得到的 $z_{\text{gen}}$ | 生成 latent 是否落在 decoder 熟悉的有效区域 |

`real round-trip` 必然不为 0，因为 VAE 的 decoder 不可能完美保留所有信息，重新 encode 后也不会完全回到原 latent。因此它是一个必要的参考下限。真正要看的不是 generated round-trip 是否为 0，而是它和 real round-trip 的差距：

$$
\Delta_{\text{RT}}
=
\operatorname{RT\text{-}RMSE}(z_{\text{gen}})
-
\operatorname{RT\text{-}RMSE}(z_{\text{real}}).
$$

如果两者接近，说明 Flow 生成的 latent 和真实 encoder latent 一样，处于 VAE decoder 能稳定处理的区域；如果 generated round-trip 明显更高，说明 Flow 输出虽然还能被 decoder 解码，但已经偏离了 VAE 训练过的 latent manifold。反过来，如果两者都很高，首先应该怀疑 VAE 的重建和 decoder，而不是 Flow。

当前实验的类别平均结果如下：

| class | mean\|Δmean\| | mean std-ratio | real round-trip | generated round-trip |
|---|---:|---:|---:|---:|
| airplane | 0.0066 | 0.9058 | 0.0913 | 0.1108 |
| automobile | 0.0061 | 0.8488 | 0.0866 | 0.1028 |
| bird | 0.0026 | 0.9100 | 0.0876 | 0.0991 |
| cat | 0.0048 | 0.8941 | 0.0880 | 0.1022 |
| deer | 0.0027 | 0.9189 | 0.0912 | 0.1022 |
| dog | 0.0041 | 0.8679 | 0.0876 | 0.1000 |
| frog | 0.0055 | 0.9379 | 0.0919 | 0.0985 |
| horse | 0.0041 | 0.9001 | 0.0883 | 0.1005 |
| ship | 0.0092 | 0.8603 | 0.0909 | 0.1048 |
| truck | 0.0091 | 0.8715 | 0.0914 | 0.1043 |

结果说明：生成 latent 的均值已经相当接近真实 latent，但标准差大多只有真实值的 85%–94%。模型生成了分布的中心，却没有覆盖完整的变化范围。这就是 under-dispersed latent：图像通常有正确的颜色块和大体语义，但局部纹理会偏安全、偏平均。

这张表中的 round-trip 也给出了第二条证据：每个类别的 generated round-trip 都高于 real round-trip。真实值约为 `0.0866–0.0919`，生成值约为 `0.0985–0.1108`，差距约为 `0.0066–0.0195`。因此当前 Flow 的问题不只是方差变小，生成点也比真实 encoder latent 更偏离 VAE manifold。

`outside_real_3sigma` 约为 0.2%–0.4%，没有显示出大量爆炸性越界。因此当前首要问题不是少数离群点，而是整体方差偏小。

## 4. 为什么逐 channel 标准化仍然不够

训练时使用了逐 channel 的标准化：

$$
x_1=\frac{z-\mu_c}{\sigma_c}.
$$

它解决的是单个 channel 的均值和尺度问题，并没有解决协方差：

$$
\Sigma_{ij}
=
\operatorname{Cov}(z_i,z_j).
$$

当前 VAE latent 的 channel 标准差差异很大。训练日志中，很多 channel 的标准差约为 `0.008–0.012`，少数 channel 的标准差约为 `0.59–0.96`。逐 channel 标准化会把它们缩放到相近范围，但 channel 之间原有的相关性、空间结构和非高斯形状仍然存在。

因此，真实 latent 可能位于一个带有强相关性的薄 manifold 上，而 Flow 的源点却来自各向同性高斯。直线路径

$$
x_t=(1-t)x_0+t x_1
$$

会穿过大量真实数据没有覆盖的区域，速度场必须在那里完成一条很难的全局运输路径。

联合分布至少还应比较：

$$
\Delta_\Sigma
=
\frac{\|\Sigma_{\text{gen}}-\Sigma_{\text{real}}\|_F}
{\|\Sigma_{\text{real}}\|_F},
$$

以及 covariance 的特征值谱、PCA 投影和不同空间 token 之间的相关性。当前 `analyze_latent_distribution.py` 主要统计 marginal，尚未计算完整 covariance，因此现有报告不能证明联合分布已经匹配。

## 5. 第二层：按空间 token 看分布

8×8 latent grid 中，每个 token 对应原图的一个空间区域。报告里的 `token_mean_abs_error` 和 `token_std_ratio` 可以把 token 下标还原成二维坐标：

$$
\text{row}=\lfloor i/8\rfloor,
\qquad
\text{col}=i\bmod 8.
$$

这一步要回答的是：Flow 的误差是否集中在某些空间区域。比如当前报告中：

- automobile 的最低 token std-ratio 约为 `0.7711`；
- ship 的最低 token std-ratio 约为 `0.7852`；
- truck 的最大 token mean error 约为 `0.0452`。

如果这些热点在多个类别中总出现在相近的二维位置，通常说明模型的空间建模或 latent 边界位置存在系统性问题；如果热点随类别变化，则更像是类别条件和物体结构的联合建模不足。

## 6. 第三层：round-trip 检查 latent manifold

对真实 latent 和生成 latent 分别执行：

$$
z
\xrightarrow{D}D(z)
\xrightarrow{E}E(D(z)).
$$

定义：

$$
\epsilon_{\text{rt}}
=
\left\|E(D(z))-z\right\|_2.
$$

真实 latent 的 round-trip error 是 VAE 自身的基线。生成 latent 如果显著更高，说明 decoder 虽然仍能输出一张图，但这个 latent 已经偏离了 decoder 训练过的有效区域。

当前实验中：

```text
real round-trip      ≈ 0.089–0.092
generated round-trip ≈ 0.098–0.111
```

生成 latent 的 round-trip 误差普遍高于真实 latent，说明它不是单纯“图片 decoder 本来就糊”，还存在 Flow 输出偏离 VAE manifold 的问题。VAE 的重建上限和 Flow 的分布误差在最后一步叠加，所以生成图会比真实重建更加柔和。

## 7. 当前结论应该怎样读

本实验的 latent Flow 不是“完全没有学会”。它已经学会了：

1. 类别条件下的 latent 均值大致位置；
2. 主要颜色和轮廓对应的低频结构；
3. VAE latent 的大致数值范围。

它没有充分学会：

1. 真实 latent 的完整方差；
2. channel 与空间 token 的联合相关性；
3. decoder 对细节敏感的那些 latent 方向；
4. 真实 latent manifold 的边界和局部曲率。

因此，`velocity MSE=1.2768` 只能说明速度回归已经收敛到一个有限容量下的水平，不能直接等价为图像质量。当前最有解释力的证据是：`std-ratio < 1` 加上 `generated round-trip > real round-trip`。

## 8. 如何复现当前诊断

使用已有脚本按类别抽取真实 latent、采样生成 latent，并生成 JSON 与 Markdown 报告：

```bash
python analyze_latent_distribution.py \
  --checkpoint outputs_flow_transformer_latent32_ds4_bs512_e200/flow_matching_best.pt \
  --vae-checkpoint outputs_vae_latent32_ds4_ssim01_lpips01_bs512_e200/vae_best.pt \
  --max-real 512 \
  --generated 512 \
  --batch-size 64 \
  --output outputs_flow_transformer_latent32_ds4_bs512_e200/latent_distribution.json
```

脚本会同时写出同名的 `.md` 报告。当前目录中的已有版本是 64 张真实图片和 64 个生成 latent 每类的诊断结果；扩大到 512 或 2048 后，分位数和尾部统计会更稳定。

需要注意，现有脚本使用 VAE posterior mean，而不是 posterior sampling。这是为了避免 VAE 自身的随机噪声混入比较，使诊断集中在 Flow 的分布误差上。

## 9. 下一步最值得补的检查

如果要把“latent 分布”从边缘统计推进到完整诊断，优先增加四类图：

1. real/generated 的每 channel histogram 或 violin plot；
2. real/generated covariance heatmap 和特征值谱；
3. PCA 投影，观察生成样本是否只挤在真实分布中心；
4. 8×8 token 的 mean error 与 std-ratio 热力图。

如果这些图确认生成分布收缩，修复顺序应是：先提高 VAE 的可重建细节和 latent 规则性，再考虑 full-covariance whitening 或 learned prior，最后才比较更大的 Flow backbone、Rectified Flow 或更多采样步数。单纯增加 Euler steps 只能减小积分误差，不能恢复 latent 中已经没有的细节，也不能补回 Flow 没有覆盖的方差。

