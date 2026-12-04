# MAE VAE + conv2d d512 Flow Transformer 实验总结

训练日期：2026-11-26  
数据：CIFAR-10  
GPU：NVIDIA GeForce RTX 5080 Laptop GPU

## 结论

这次实验已经证明当前路线可以生成具有类别语义的 CIFAR-10 图像：飞机、汽车、船和卡车
等类别经常能恢复可辨认的整体轮廓，动物类别也有明显进步。和此前大量随机色块或无明确
对象的 Flow 样本相比，这是一次明显的质量跃迁。

但结果还没有达到“生成质量好”的标准。主要剩余问题是局部结构不稳定、动物肢体和细长
部件容易变形、纹理偏软。训练 loss 与 held-out loss 很接近，说明当前不是典型的过拟合；
问题更多来自 velocity 回归目标、有限训练预算以及高维 joint latent distribution 尚未
充分拟合。

![final samples](flow_matching_best.png)

## 配置

```text
VAE checkpoint = outputs_vae_latent4_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt
VAE latent = [B,4,16,16]
Flow tokens = [B,256,4]
Flow target = posterior sample
input adapter = Conv2d(4 -> 512, kernel=3, padding=1)
d_model = 512
n_head = 8
n_layer = 12
conditioning = AdaLN-Zero
position embedding = 2D sinusoidal
output adapter = Conv2d(512 -> 4, kernel=3, padding=1)
gradient checkpointing = True
batch size = 256
epochs = 160
learning rate = 2e-4
scheduler = CosineAnnealingWarmRestarts
T_0 = 40
T_mult = 1
latent normalization = False
decoder-aware loss = False
sampling = 50-step Euler
parameters = 58,071,044
```

训练使用连续时间 \(t\sim\mathcal U[0,1)\)，Flow loss 是 velocity MSE：

$$
\mathcal L=
\operatorname{MSE}
\left(
v_\theta(x_t,t,y),
x_1-x_0
\right).
$$

## 训练结果

| 项目 | 结果 |
|---|---:|
| 完成 epochs | 160 |
| optimizer steps | 31,200 |
| 总训练耗时 | 9.13 小时 |
| 首个 epoch loss | 1.540035 |
| 最终 best loss | **1.3028777** |
| best checkpoint epoch | 159 |
| test velocity MSE | **1.3095196** |
| train/held-out 相对差 | 约 0.51% |
| 最后 20 epoch 平均耗时 | 约 202.7 秒 |

训练 loss 从 1.540035 降到 1.302878，下降约 15.4%。学习率 warm restart 发生在
epoch 40、80 和 120，重启后短时间内 loss 上升再继续下降，符合当前 schedule。

held-out MSE 只比 training best 高约 0.51%，没有发现明显过拟合。最终 epoch 又刷新了
best，说明模型在 160 epochs 结束时仍有轻微改善，但下降速度已经很小。

## 生成效果

最终 best 和最后一个 epoch 的固定噪声生成图完全相同，因为 best 就是 epoch 159。

表现较好的部分：

- airplane、automobile、ship 和 truck 经常有清晰的类别轮廓；
- 类别之间的大体颜色、背景和物体尺度存在明显差异；
- 同类样本不再坍缩成同一张图，具有背景、姿态和颜色变化；
- label 条件、采样方向和 VAE decoder 接口都已确认有效。

仍然明显的问题：

- 鸟、猫、狗等细粒度动物容易丢失脸部、腿部和身体边界；
- 飞机机翼、车辆车窗和船体局部结构会变形；
- 部分样本只有“像某个类别的场景”，但主体不够清晰；
- 图像整体偏软，高频纹理和锐利边缘不足；
- 少数样本会混合多个物体的局部特征。

## Latent 分布诊断

诊断使用每类 512 张真实图片和 512 个 Flow 生成 latent，共 5,120 个真实样本和 5,120
个生成样本。所有指标在完整 `16×16` spatial grid 上计算。

| class | mean abs error | std ratio | outside 3σ | real round-trip | generated round-trip |
|---|---:|---:|---:|---:|---:|
| airplane | 0.0465 | 0.9650 | 0.0038 | 0.5870 | 0.5799 |
| automobile | 0.0392 | 0.9576 | 0.0023 | 0.5872 | 0.5774 |
| bird | 0.0322 | 0.9919 | 0.0046 | 0.5746 | 0.5611 |
| cat | 0.0055 | 0.9638 | 0.0031 | 0.5780 | 0.5657 |
| deer | 0.0236 | 0.9483 | 0.0029 | 0.5712 | 0.5580 |
| dog | 0.0113 | 0.9428 | 0.0027 | 0.5746 | 0.5617 |
| frog | 0.0173 | 0.9606 | 0.0030 | 0.5712 | 0.5608 |
| horse | 0.0136 | 0.9625 | 0.0026 | 0.5739 | 0.5620 |
| ship | 0.0210 | 0.9380 | 0.0026 | 0.5868 | 0.5744 |
| truck | 0.0181 | 0.9559 | 0.0022 | 0.5911 | 0.5796 |

10 类平均结果：

| 指标 | 平均值 |
|---|---:|
| channel mean absolute error | 0.02283 |
| generated / real std ratio | **0.95866** |
| outside real 3σ | **0.00299** |
| real round-trip RMSE | 0.57955 |
| generated round-trip RMSE | **0.56807** |

这意味着：

1. 生成 latent 的边际方差只比真实 posterior 小约 4.1%，明显好于旧实验的
   under-dispersion。
2. 只有约 0.30% 的生成元素落在真实类别 3σ 之外，没有整体尾部爆炸。
3. generated round-trip 反而比 real round-trip 低约 0.0115，说明生成 latent
   没有被 decoder 推到陌生区域；它更接近一种平滑、中心化但仍可解码的区域。
4. 边际统计接近并不保证空间和 channel 的 joint covariance 正确。当前视觉缺陷主要
   存在于“局部相对位置、部件关系和纹理”这些不仅由 channel mean/std 表达的维度。

完整逐类别、逐 token 报告见：

- `latent_distribution.json`
- `latent_distribution.md`

## 50-step 与 100-step 采样

使用完全相同的初始噪声，把 50-step Euler 增加到 100-step 后：

| 指标 | 50 vs 100 steps |
|---|---:|
| image MSE | 0.0000600 |
| image MAE | 0.00573 |
| image SSIM | **0.99836** |

两组的生成图几乎相同，视觉差异远小于 Flow 本身的剩余误差。因此当前 50-step
采样已经足够；继续增加 Euler steps 不会解决主体模糊和局部结构问题。

100-step 对照图：`flow_matching_best_100steps.png`

## 原因判断

这次结果说明以下问题已经被排除：

- Flow 的积分方向没有反；
- token reshape 和 VAE decoder 接口没有错；
- label one-hot 条件能够影响生成结果；
- conv2d 输入和输出 adapter 工作正常；
- 50-step Euler 不是当前主要误差来源。

仍然存在的主要瓶颈：

1. **joint distribution 仍未充分学习。**  
   marginal std 和 3σ 范围已经接近，但局部空间关系、对象部件和同 pixel/channel 之间
   的相关结构仍有错误。

2. **velocity MSE 偏向条件平均。**  
   当高维 latent 存在多种合理细节时，回归目标容易学到稳定但平滑的中心速度场。

3. **训练仍有一点欠拟合。**  
   最后 epoch 仍刷新 best，且小数据过拟合诊断曾表明优化步数不足。继续训练仍可能改善，
   但单靠再跑 160 epochs 的收益预计会递减。

4. **VAE 仍有 1 个近先验 channel。**  
   MAE VAE 有 3 个强有效 channel，第 4 个信号较弱。Flow 仍需为它分配容量，但可生成
   信息受 VAE 的 rate-distortion 折中限制。

5. **类别条件和图像细节不是同一个自由度。**  
   当前 label 通过 AdaLN-Zero 调制整个网络，足以决定大类和场景，但不一定能在每个
   spatial token 上强约束局部部件。

## 下一步建议

按投入产出排序：

1. **保留当前模型作为新 baseline，先不要继续加深或加宽 Transformer。**  
   train/held-out gap 很小，当前不是容量不足或过拟合，盲目把 d_model 翻倍不是高收益
   方案。

2. **加入 EMA。**  
   当前没有 weight averaging。Flow 后期的 optimizer 噪声会进入采样，EMA 通常能以很小
   的训练成本改善稳定性、边缘和样本一致性。

3. **加入 classifier-free guidance。**  
   训练时以约 10% 概率丢弃 label，采样时比较 conditional 与 unconditional velocity。
   这是增强类别主体和构图的直接方案，也能暴露当前 label 条件是否被利用充分。

4. **尝试 token-level label injection。**  
   除了 AdaLN 的全局调制，把 class embedding 广播加到每个 spatial token，增强局部
   类别约束。

5. **最后再做 decoder-aware perceptual loss。**  
   当前 optional decoder loss 仍是像素 MSE。可考虑低权重的 LPIPS 或 SSIM 端点约束，
   但需要重新标定权重，避免 velocity 目标被 decoder 项支配。

6. **从当前 checkpoint 做受控续训。**  
   新实验只改变一个变量，例如加入 EMA，或从 epoch 159 续训 40–80 epochs。这样能判断
   收益来自更长训练还是新机制。

## 产物

- `flow_matching_best.pt`：epoch 159 best checkpoint
- `flow_matching_best.png`：50-step 固定噪声生成图
- `flow_matching_best_100steps.png`：100-step 对照图
- `flow_matching_epoch.pt`：最后一个 epoch checkpoint，本轮与 best 相同
- `heldout_velocity.json`：完整 test set velocity loss
- `latent_distribution.json`：完整类别和 token 诊断
- `latent_distribution.md`：可读 latent 分布报告
