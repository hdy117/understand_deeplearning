# CIFAR-10 VAE 与 Flow Matching 实验总结

更新日期：2026-11-26  
数据：CIFAR-10，32×32 RGB，训练集 50,000 张，测试集 10,000 张  
设备：NVIDIA GeForce RTX 5080 Laptop GPU

> **当前项目最重要的经验：** 过往做了大量 VAE 试验，但单纯增加 latent channels、
> backbone 或 Flow Transformer 的容量都没有带来决定性改善。真正有效的方向是先改善
> latent 与图像之间的空间接口，再修正 decoder 的优化目标。
>
> 其中收益最直接的一步，是把 `downsample_factor` 从 8 降到 4，再降到 2。
> 对 32×32 图像，这会把 latent grid 从 4×4 依次扩大到 8×8 和 16×16，对应 tokens
> 从 16 增加到 64，再增加到 256。更密的 grid 让 encoder 有机会保留更多位置、边界和
> 局部纹理，而不是过早把整张图压成少量高度混合的 spatial tokens。增加 channel 只是
> 在每个 token 上多给几维容量；增加 token 数则直接保留了“东西在哪里、以什么形状出现”
> 的信息，因此对这一阶段的重建收益更根本。代价是 attention 的 token-pair 数会从 256
> 增至 4,096，再增至 65,536，所以后续 Flow 使用较小的 channel width 和 d32/d64 来控制
> 成本；这项计算换来的空间保真度，比继续堆高 d_model 更值得。
>
> 空间接口变好以后，训练目标也需要同步改善：加入 SSIM 与 LPIPS 会分别约束局部结构
> 和人眼感知相似性，使 decoder 不再只顾逐像素数值；最后把主像素重建项从 MSE 改为
> MAE，进一步降低少数大误差对优化方向的支配，使边缘、颜色块和 posterior sampling
> 更稳定。这三步依次解决“空间信息是否还在”“重建应追求什么结构”和“像素误差应怎样
> 聚合”，共同构成了当前最佳 VAE 的主要增益。

## 结论

本轮保留下来的两个 VAE 都是

```text
downsample_factor = 2
latent_channels = 4
hidden_channels = (32, 64, 64, 64)
latent shape = 4×16×16
tokens = 16×16 = 256
batch_size = 256
epochs = 100
KL weight = 1.25e-5
SSIM weight = 0.1
LPIPS weight = 0.1
```

两条实验唯一的实质差别是主重建项：一条使用 MSE，另一条使用 MAE。MAE 版本在完整的
10,000 张 test images 上全面胜出：

| 模型 | mean MSE ↓ | sample MSE ↓ | mean SSIM ↑ | sample SSIM ↑ | mean LPIPS ↓ | sample LPIPS ↓ |
|---|---:|---:|---:|---:|---:|---:|
| MSE | 0.001194 | 0.001852 | 0.9619 | 0.9493 | 0.007065 | 0.007810 |
| **MAE** | **0.000789** | **0.000992** | **0.9715** | **0.9657** | **0.003513** | **0.004168** |

MAE 把 mean reconstruction MSE 降低了约 33.9%，把 posterior-sample reconstruction
MSE 降低了约 46.5%。更关键的是，posterior sample 与 posterior mean 解码结果之间的
MSE 从 0.001031 降到 0.000262，降低了约 74.6%。这说明 MAE checkpoint 对 latent
sampling noise 更稳定，因而比 MSE checkpoint 更适合作为生成模型前面的 VAE。

所以两个目录都应保留：MSE 是严格的控制组，MAE 是当前推荐模型。

## 评估口径

旧报告里有些 VAE 只记录了 posterior mean 指标，有些只记录了训练验证集指标。为了能在
同一张表里比较，本次把当前仍存在、且已经完成训练的 VAE best checkpoints 放到同一套
协议下评估：

- 使用完整 test set，共 10,000 张图片；
- `mean` 表示 `decoder(mu)`；
- `sample` 表示 `decoder(mu + sigma * epsilon)`，随机种子固定为 1234；
- MSE、MAE、PSNR、SSIM、LPIPS 都先按样本计算，再对全测试集取平均；
- 所有测试都只使用 `test/`，没有用 test images 训练；
- “强有效 channel”定义为平均 SNR > 1：

$$
\mathrm{SNR}_c
=
\frac{\operatorname{Var}(\mu_c)}
{\mathbb{E}[\sigma_c^2]}
=
\frac{\operatorname{std}(\mu_c)^2}
{\operatorname{RMS}(\sigma_c)^2}.
$$

SNR 统计汇总了全部 10 个类别和全部 spatial positions。channel index 只是训练后形成的
坐标，并不具有稳定的语义；不同 checkpoint 的 channel 会置换，不能把“channel 0”
固定理解为同一种视觉属性。

## 实验路线

这组实验逐步从像素空间、过宽 latent 和弱条件 Flow，推进到更合理的空间分辨率、有效
latent width 与重建目标：

```mermaid
flowchart LR
    P["Pixel Flow / DDPM<br/>直接建模 32×32 图像"] --> D4["ds4 VAE<br/>8×8 latent grid"]
    D4 --> C32["32-channel VAE<br/>只有少量 channel 有效"]
    C32 --> C4["ds4 ch4/ch6/ch16<br/>增加 channel 没有解决 collapse"]
    C4 --> DS2["ds2 VAE<br/>16×16 latent grid"]
    DS2 --> W["比较 4/8 channels<br/>与大小 backbone"]
    W --> H["hidden=(32,64,64,64)<br/>当前最佳 backbone"]
    H --> L["比较 MSE 与 MAE"]
    L --> BEST["MSE control<br/>MAE winner"]
```

## Pixel-space baselines

在 latent 路线之前，pixel U-Net 已经证明训练、条件注入、采样方向和可视化链路本身可以
工作。Pixel DDPM 是旧实验中视觉最清晰的一条，Pixel Flow 的采样更简单。

| 模型 | 训练 epoch | best loss | 结论 |
|---|---:|---:|---|
| Pixel Flow | 200 | 0.179095 | 可生成清晰的类别结构 |
| Pixel Flow continuation | 400 | **0.177583** | 比 200 epoch 改善约 0.84%，变化属于细节级 |
| Pixel DDPM | 200 | 0.030994 | 旧路线中视觉质量最好 |
| Pixel DDPM continuation | 400 | **0.030662** | 比 200 epoch 改善约 1.07% |

续训确认了 checkpoint、optimizer 和 scheduler 能完整恢复，但也说明继续训练只带来很小
的收益。pixel 路线有两个局限：每一步都处理

$$
3\times32\times32=3072
$$

个像素值，并且无法直接复用 VAE latent generation 的接口。它适合作为质量 baseline，
不适合回答 VAE latent 是否可生成这个研究问题，因此清理后不保留。

## VAE 实验总表

下表中的指标都在完整 CIFAR-10 test set 上得到。latent width 从 4 增加到 8、16、32
时，真正有效的 width 没有按比例增长；这与“channel 越多，可生成信息就越多”的直觉相反。

| 实验 | latent | hidden | 参数 | 主损失 | mean MSE | sample MSE | mean SSIM | sample SSIM | 强有效 channel |
|---|---:|---|---:|---|---:|---:|---:|---:|---|
| ds4/ch4 | `4×8×8` | `(32,64,128,256)` | 1,768,523 | MSE | 0.003598 | 0.005629 | 0.8835 | 0.8525 | 2/4 |
| ds4/ch6 | `6×8×8` | `(32,64,128,256)` | 1,774,159 | MSE | 0.003701 | 0.005876 | 0.8838 | 0.8497 | 2/6 |
| ds4/ch16 | `16×8×8` | `(32,64,128,256)` | 1,802,339 | MSE | 0.003519 | 0.005712 | 0.8858 | 0.8513 | 2/16 |
| ds2/ch4 big | `4×16×16` | `(32,64,128,256)` | 1,768,523 | MSE | 0.001748 | 0.002792 | 0.9448 | 0.9333 | 2/4 |
| ds2/ch8 big | `8×16×16` | `(32,64,128,256)` | 1,779,795 | MSE | 0.001096 | 0.001746 | 0.9635 | 0.9530 | 2/8 |
| ds2/ch4 small | `4×16×16` | `(32,64,64,64)` | 393,995 | MSE | 0.001194 | 0.001852 | 0.9619 | 0.9493 | 2/4 |
| ds2/ch8 small | `8×16×16` | `(32,64,64,64)` | 396,819 | MSE | 0.001210 | 0.001850 | 0.9616 | 0.9492 | 2/8 |
| ds2/ch4 tiny | `4×16×16` | `(16,32,32,32)` | 100,235 | MSE | 0.002307 | 0.002969 | 0.9467 | 0.9312 | 2/4 |
| **ds2/ch4 small-MAE** | `4×16×16` | `(32,64,64,64)` | 393,995 | **MAE** | **0.000789** | **0.000992** | **0.9715** | **0.9657** | **3/4** |

早期 32-channel ds4 VAE 的 mean reconstruction MSE 约为 0.003529；posterior sample
重建约为 0.00575。对它做逐 channel 诊断时，32 个 channel 中约有 28 个的 `mu`
几乎不随图像变化，同时 `sigma` 接近 1。于是 Flow 从高斯先验生成这些 inactive
dimensions 后，decoder 看到的只是与图像无关的随机噪声。这个发现直接促成了后续缩短
latent width 和调整 VAE objective 的实验。

## Downsample factor 是最大的单项收益

保持 ch4 大致不变，把 ds4 的 `4×8×8` latent 改成 ds2 的 `4×16×16` 后，mean MSE
约下降 51.4%，sample MSE 约下降 50.5%。这说明 8×8 grid 太粗，空间 bottleneck 比
latent channel 数更先限制了重建。

继续把 ds2/ch4 的 hidden backbone 从 `(32,64,128,256)` 缩到
`(32,64,64,64)`，参数量减少约 77.7%，但 mean MSE 仍然较低，SSIM 还更高。该比较中
KL 权重也不同，不能说宽度变窄本身一定更好；可以确定的是，大 backbone 并不是取得好
重建的必要条件。

再把 hidden 缩到 `(16,32,32,32)` 后，mean MSE 从 0.001194 升到 0.002307，LPIPS
约变成 3.4 倍。此时输出卷积层自身已成为瓶颈。因此 `(32,64,64,64)` 是当前准确率和
参数效率之间最合适的折中。

## 增加 latent channels 没有解决 posterior collapse

几个 decoder 都能用大约 2 个强 channel 恢复出相当完整的 32×32 图像；增加到 8 或
16 channels 后，大部分新 channel 仍保持接近先验的统计：

$$
\mu_c\approx 0,\qquad \sigma_c\approx 1,
$$

因此这些 channel 对 decoder 几乎没有信息量，却会进入 Flow 的训练目标。Flow 仍需学习
如何从先验采样这些维度，但其中很少包含可区分的图像信息。

这解释了前期的核心矛盾：

| 表面上发生的事 | 实际发生的事 |
|---|---|
| latent width 变大 | 有效 rank 没有明显变大 |
| Flow 参数和训练量增加 | 大量容量用于拟合噪声或近先验维度 |
| 生成 latent 的边缘统计接近 1 | joint covariance 和 spatial structure 仍不对 |
| decoder 能给出颜色和轮廓 | 细节与高频纹理仍然丢失 |

“固定 4 个 channel”也只是对当前 checkpoint 的描述，不是可靠架构结论。不同 seed、
loss 和 bottleneck 下，有效 channel 的编号会变化。更合理的处理顺序是旋转和 whitening
latent coordinates，再根据 SNR 或 PCA variance 判断有效 rank；直接硬编码某几个
channel index 容易在换 checkpoint 后失效。

## MSE 与 MAE

MSE 的最优解偏向条件均值，因此局部大误差会被二次放大，decoder 更容易选择平滑解。
MAE 对大误差的惩罚是线性的，在 CIFAR-10 这种小图上会更关注边缘、颜色块和稳定的整体
像素关系。这个倾向与观测完全一致：

- posterior mean MSE 从 0.001194 降到 0.000789；
- posterior sample MSE 从 0.001852 降到 0.000992；
- mean LPIPS 从 0.007065 降到 0.003513；
- sample 与 mean 解码结果之间的 MSE 从 0.001031 降到 0.000262；
- 强有效 channel 从 2 个增加到 3 个；
- mean KL/image 从 660.3 升到 1,145.6，表示 posterior 写入了更多信息。

MAE 版本的 MAE、SSIM、LPIPS 也全面优于 MSE 版本，不是用另一个指标换来的单一改善。
它仍有一个 inactive channel，但 sample reconstruction 已经接近 mean reconstruction。

### MSE 与 MAE 的 latent 特征直接对比

为了确认两种损失是否只改变 decoder 输出，使用相同的 10,000 张 test images 对两个
encoder 同时编码，并把每个 latent 的 `[image, height, width]` 展开。总观测数是
`10,000×16×16=2,560,000`。两组 channel 的最佳绝对相关 matching 都是 identity，
但相关系数平均只有 `0.642`，所以它们的 latent 数值不能当作同一个坐标系。

| channel | MSE `std(mu)` | MAE `std(mu)` | MSE `sigma_rms` | MAE `sigma_rms` | MSE SNR | MAE SNR |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.972 | 0.988 | 0.247 | 0.106 | 15.51 | 86.32 |
| 1 | 0.854 | 0.953 | 0.518 | 0.252 | 2.72 | 14.34 |
| 2 | 0.022 | 0.033 | 0.999 | 0.992 | 0.0005 | 0.0011 |
| 3 | 0.499 | 0.750 | 0.863 | 0.626 | 0.33 | 1.43 |

MAE 版本的 channel 0、1、3 都有更大的 image-dependent signal 和更小的 posterior
noise；channel 2 在两种模型中都接近 collapsed。尤其 channel 3 从 MSE 版本的弱信号
变成了 MAE 版本的有效信号。

同一张图片的 latent 直接差异如下，channel 按最佳 matching 对齐：

```text
mu direct MAE:     [0.346, 0.384, 0.027, 0.440]
mu direct RMSE:    [0.464, 0.505, 0.035, 0.597]
sample direct MAE: [0.367, 0.447, 0.030, 0.487]
```

对应的 absolute correlation matrix 是：

```text
[[0.888, 0.133, 0.007, 0.004],
 [0.118, 0.850, 0.010, 0.080],
 [0.005, 0.021, 0.223, 0.109],
 [0.002, 0.082, 0.031, 0.608]]
```

这说明两种 VAE 保留了相近的主要方向，但 MAE 重新调整了 signal amplitude 和 posterior
variance。后续 Flow 必须使用最终选定的 VAE checkpoint 重新训练，不能把 MSE VAE 的
Flow 直接接到 MAE VAE 上。

## Posterior mean 与 posterior sample

VAE 训练时使用重参数化样本

$$
z=\mu+\sigma\odot\epsilon,
\qquad
\epsilon\sim\mathcal N(0,I),
$$

因此 decoder 实际学习的是如何解释 posterior samples。生成模型要替代 encoder 时，Flow
的 target 也应使用 posterior samples，才能保持接口一致。

posterior mean 可以产生更清晰、更稳定的重建，因为它去掉了 sampling noise；但它改变了
Flow 要学习的分布。若 VAE 的有效 channel 很少、inactive channel 很多，用 mean 训练
Flow 容易进一步收缩 variance，最后生成“安全但模糊”的 latent。当前 MAE VAE 的 mean
与 sample 输出差距已经很小，因此更适合直接用 sample target 做下一步生成实验。

这里的 test images 只用于最终 evaluation。VAE 的 `reconstruction.png` 使用训练时独立
构造的固定 test preview；本次统一指标则重新遍历完整 test set。

## Token 形状与 flatten 顺序

对 4-channel ds2 VAE，encoder 输出：

$$
[B,4,16,16].
$$

`encode_tokens()` 先按行优先展开空间位置，再交换 channel 与 token 维：

$$
[B,4,16,16]
\xrightarrow{\text{flatten spatial}}
[B,4,256]
\xrightarrow{\text{transpose}}
[B,256,4].
$$

所以 Flow 看到的是 256 个 spatial tokens，每个 token 有 4 个 channel。旧 32-channel
ds4 模型对应的流程是

```text
[B,32,8,8]
→ flatten(8×8)
→ [B,32,64]
→ transpose
→ [B,64,32]
```

`[B,64,32]` 中的 32 是 channel 数，不是 spatial grid 的边长；64 才是 token 数。
decode 时执行相反变换。

## Flow Matching 实验

Flow 的目标是从标准 Gaussian 源点输运到 VAE encoder 产生的 latent。训练每个 batch
随机采连续时间 $t\in[0,1)$，构造

$$
x_t=(1-t)x_0+t x_1,
\qquad
v=x_1-x_0,
$$

并回归速度 $v$。所有最终生成都使用 100-step Euler integration；这里的 100 是采样
步数，不是训练 epoch，也不是 optimizer step 数。

| 批次 | 模型与用途 | 配置 | 结果/结论 |
|---|---|---|---|
| ds4 latent32 baseline | 第一版 Transformer Flow | 64 tokens、d128、6 layers、100 sampling steps | best velocity MSE 1.27678；生成 latent under-dispersed，图偏柔 |
| ds4 latent4 结构消融 | 线性 token 输入，1D position | d32/h4/l8，bs512，200 epochs | train MSE 1.519100，作为结构 baseline |
| ds4 latent4 2D pos | 把 `(row,col)` 显式编码 | d32/h4/l8 | train MSE 1.518649；2D 坐标本身只带来很小改善 |
| + conv-concat input | 3×3 conv 特征与原 channel 拼接 | d32/h4/l8 | 1.514658，有小幅改善 |
| + conv output head | 保留 2D grid 的输出头 | d32/h4/l8 | train 1.510074，held-out 1.508648，是最稳定的 d32 ds4 baseline |
| decoder-aware | 冻结 VAE decoder，增加图像 reconstruction loss | d32/h4/l8，λ=50，bs128 | 视觉略有改善但幅度很小；总 loss 加入 decoder 项后不能与 velocity-only 直接比较 |
| d_model=64 | 仅把 width 从 32 提到 64 | d64/h4/l8，623,472 参数 | test velocity MSE 1.499952；比 d32 改善约 0.58%，不是质变 |
| 去掉 latent normalization | 直接在原始 posterior sample 坐标训练 | d64/h4/l8 | test velocity MSE 1.504843，比 normalized 略差，图像近似 |
| warm restart | CosineWarmRestarts，T0=40 epochs | d64/h4/l8 | test velocity MSE 1.501291；略好于 one-shot cosine 的 held-out，但 covariance 没改善 |
| 4-channel，16 layers | 单纯加深 | d64/h4/l16，目标是 1000 epochs | 第 76 个 epoch 后停止，best_loss 仍为 `inf`，无法形成有效结论 |
| 16-channel，16 layers | 同时增宽 VAE latent 和 Flow 深度 | d64/h4/l16，bs512 | 训练到 epoch 716；best velocity 1.550887，test 1.551312；更多 channel 没有解决 collapse |
| ds2 d128 partial | 4/8-channel samples，256 tokens | d128/h16/l8，bs256 | 两条都因每 epoch 约 130 秒而在 epoch 45 后停止，不能当最终结果 |
| ds2 d32/ch4 | 256 tokens，完成训练 | d32/h8/l8，bs256，100 epochs | train 1.478903，test 1.478747，159,088 参数 |
| ds2 d32/ch8 | 256 tokens，完成训练 | d32/h8/l8，bs256，100 epochs | train 1.529182，test 1.533403，160,960 参数 |

ds2 的 d32 小模型在 epoch 45 时对 ch4 已达到约 1.4967，而同时运行的 d128 为
1.5079；d128 每 epoch 又慢了约 6.5 倍。大的 d_model 没有展示出足以抵消训练成本
的收益，因此当时停止 d128，改为同时跑 ch4/ch8 的 d32 是合理决策。

## Flow 的关键诊断

只在 velocity MSE 上判断生成质量不够。报告同时检查：

- 每个 channel 的 mean/std 是否匹配；
- 真实 latent 的 3σ 外概率；
- latent covariance relative error；
- correlation matrix RMSE；
- `latent -> decode -> encode -> latent` 的 round-trip error；
- 类别标签对同噪声生成结果的影响。

DS4/ch4 的 d32 到 d64 比较显示，d64 只把 held-out velocity MSE 从
1.508648 降到 1.499952。它改善了 mean 和 covariance 的一小部分，却没有修复联合
covariance，也没有让生成图从模糊色块变成稳定物体。这说明 `d_model` 不是主要瓶颈。

ds2 d32 的两个完成实验提供了更直接的证据：

| 指标 | ch4 | ch8 |
|---|---:|---:|
| train velocity MSE | **1.478903** | 1.529182 |
| held-out velocity MSE | **1.478747** | 1.533403 |
| 生成/真实 std ratio（10 类汇总） | **0.9718** | 0.9639 |
| outside real 3σ | 0.00263 | **0.00213** |
| covariance relative error | **0.9765** | 1.1601 |
| correlation RMSE | 0.06464 | **0.06332** |

ch8 的 VAE 重建设有明显好于 ch4，但 Flow 的 velocity、variance 和 covariance 都更差。
多出来的 latent dimensions 主要是更难运输的近先验维度。因此当前没有证据支持把 latent
width 再加回去。

class-label 诊断使用 500 张 test images/class。对 ds4 ch4 d64 Flow：

| 指标 | 结果 |
|---|---:|
| 真实 latent 的 10-class classifier test accuracy | 0.3809 |
| correct-label generated latent accuracy | 0.3367 |
| fixed-noise 改变 label 后的 accuracy | 0.3547 |
| chance accuracy | 0.1000 |
| label 引起的变化 / 类内自然变化 | 0.1827 |

标签不是完全无效，但它只解释了约 18% 的类内自然变化。Flow 明显更擅长生成类别对应的
整体颜色和粗糙轮廓，难以稳定恢复边界、纹理和局部部件。

## 是否欠拟合

专门的 overfit diagnosis 用 10 张图片和 100 张图片做小数据控制：

| subset | optimizer steps | final velocity MSE | nearest latent RMSE | nearest image MSE |
|---|---:|---:|---:|---:|
| 10 images | 2,000 | 0.933 | 0.612 | 0.00840 |
| 100 images | 5,000 | 1.169 | 0.793 | 0.01651 |
| 100 images | 20,000 | **1.060** | **0.640** | **0.00787** |

10 张图片能被清楚记住，说明 Flow 的方向、符号、decoder interface 和 token reshape
都没有根本错误。100 张图片从 5,000 增至 20,000 steps 后，velocity MSE 下降 9.3%，
nearest training-image MSE 下降 52.3%，而且 loss 尚未收敛。这是欠拟合的证据，不是
过拟合。

完整训练的实际 optimizer steps 为：

$$
\left\lfloor \frac{50{,}000}{512}\right\rfloor\times200=19{,}400,
$$

以及

$$
\left\lfloor \frac{50{,}000}{256}\right\rfloor\times100=19{,}500.
$$

两者都只遍历 50,000 张训练图约 100 到 200 次。小数据诊断中，一张图对应的梯度更新次数
高出几个数量级。不过“欠拟合”只是问题的一部分；即便 velocity loss 降低，VAE 的有效
rank、joint covariance 和 decoder manifold 仍会限制最终图像质量。

## 对早期问题的直接回答

### 为什么 posterior sample 重建突然变差

32-channel checkpoint 的多数维度满足 `mu≈0, sigma≈1`。把这些维度加入 sample 后，
decoder 收到的是很大的随机噪声；decoder 可能已经学会在局部抑制这些噪声，所以仍能
输出轮廓，但纹理和细节会不稳定。mean reconstruction 把噪声置零，因此看起来好很多。

### 十个类别是否总是同样几个 channel 有信息

十个类别都参与了训练和测试；所有类别都有正确的大类结构，Aggregate 统计也显示有效
rank 持续远小于配置 width。但“哪几个 index 有效”不是跨模型稳定常数。channel 会置换，
而且不同类别可能使用不同子空间。报告中的 channel 数量是联合诊断，不是固定的语义表。

### 其他 channel 是否纯噪声

对当前 checkpoint，它们大多接近先验：`std(mu)` 很小、`sigma` 接近 1，对图像贡献弱。
更准确的说法是“近零信息维度”，不是数学上永远严格的纯噪声。把它们硬删掉也有风险，
因为 decoder 可能依赖很小的跨 channel 组合；正确做法应配合 PCA/whitening、有效 rank
诊断和重新训练验证。

### latent 是否应直接改成 4 channels

当前实验支持“4 channels 比 8、16、32 更划算”，因为额外 channels 没有增加同样比例的
有效信息，反而增加 Flow 难度。但这不是要永久固定为 4；目标应是先解决 posterior
collapse，让 width 真正被利用。MAE/ch4 是当前最佳可生成候选，不是 latent width 的
理论终点。

### d_model=64 是否过大

实验证据相反。d64 只比 d32 好约 0.6%，而 ds2/d32 用约 16 万参数就完成了 100 epochs，
并得到更低的 held-out loss。增大 d_model 不是当前优先级；更大的问题在 target latent
和训练预算。

### 训练与采样 step

CIFAR-10、bs512、200 epochs 约对应 19,400 个优化 step；bs256、100 epochs 约对应
19,500 个。生成阶段统一使用 100 个 Euler sampling steps。训练时的连续时间
`t` 每 batch 随机采样，不固定成 100 档 diffusion timestep。

### Flow 的通用 target 应该选 mean 还是 sample

VAE 是 stochastic encoder，训练目标就是 posterior sample，因此让 Flow 学习 sample
分布是概念上一致的通用做法。posterior mean 适合确定性重建 baseline，也能降低早期
噪声，但它会缩窄目标分布。当前 MAE VAE 的 mean/sample 差距已经足够小，新的主实验
应使用 posterior sample，并保留 mean 作为对照。

## 清理结论

保留以下两个 VAE 目录作为当前 baseline 与最佳候选：

- [MSE baseline](./outputs_vae_latent4_ds2_h32_64_64_64_kl1p25e5_bs256_e100/)
- [MAE winner](./outputs_vae_latent4_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/)
- [MSE/MAE latent 特征统计](./vae_ds2_mse_vs_mae_latent_features.json)

两个目录都含 `vae_best.pt`、`vae_latest.pt`、best/latest reconstruction previews。

| 保留 checkpoint | SHA-256 |
|---|---|
| `...kl1p25e5.../vae_best.pt` | `e67e5671c9ef674463a19b492d56d42d8c54f2135ed8f15ebf4bba436298a221` |
| `...mae_kl1p25e5.../vae_best.pt` | `3e3d7341432e8feb08b28f404c2a638bde88d15dd8ce30c89fab1b350de0caae` |

清理前共有 34 个 `outputs_*` 目录。保留 2 个 VAE 后，其余已验证或不完整的实验产物包括：

- 4 个 pixel Flow/DDPM outputs；
- 14 个 Flow Transformer outputs；
- 9 个未保留的 VAE outputs；
- 4 个 VAE comparison outputs；
- 1 个 overfit diagnosis output；
- 旧训练日志和已经并入本报告的实验统计 JSON/Markdown。

这些内容不再保留，合计 32 个 output directories。源码、测试、架构说明、VAE
教学文档和本报告不受清理影响。

## 下一步建议

下一步应先用 MAE VAE 的 posterior samples 重新训练 Flow，保证 target coordinates
与最终生成接口一致。训练前先做 10 类、全 spatial grid 的 SNR/PCA 诊断，记录有效
rank、channel covariance 和 sample/mean 差异。

Flow 侧优先复用 256 tokens、2D position、conv-concat input、conv output 和较小的
d32 或 d64 model；先增加有效 optimizer steps，再判断是否需要更大模型。对 latent
distribution 的评估必须同时看 marginal std、joint covariance、round-trip error 和
视觉类别一致性。单独追求更低的 velocity MSE 已被证明会掩盖生成质量失败。
