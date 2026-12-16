# Transformer 实验索引

`transformer/` 是从零实现的 ViT，在 CIFAR-10 上做 10 类分类。这里索引 `experiments/` 下的全部实验，以及 `cfg/` 下对应的配置。

每个实验目录通常包含：

| 文件 | 内容 |
|---|---|
| `model_config.json` / `train_config.json` | 本次实验完整配置（老实验可能缺少 train_config） |
| `best.pt` / `last.pt` | best test_acc 与最后一个 epoch 的权重 |
| `history.json` | 逐 epoch 的 loss / train_acc / test_acc / lr / 用时 |
| `run_meta.json` | 命令、设备、耗时等运行信息（部分老实验没有） |
| `tensorboard/` | TensorBoard event 文件 |

## 全部实验

噪声基准：10k 测试集的标准误约 **±0.46 pt**，小于 1σ 的差异不能当真。

| 实验 | 目录 | 关键差异 | best test_acc | train_acc@40 | 用时 | 状态 |
|---|---|---|---|---|---|---|
| exp001 | [exp001-patch4-d384-linear](../experiments/exp001-patch4-d384-linear/) | patch4 线性 stem，d384，64 token，无 out_proj，warmup 300 | **0.7093** | 0.8499 | 8.3 min | 完成 |
| exp002 | [exp002-conv2x2-d256-l8](../experiments/exp002-conv2x2-d256-l8/) | conv2x2，d256，256 token，无 out_proj，warmup 300 | 0.7026 | 0.7873 | 29.9 min | 完成 |
| exp003 | [exp003-interrupted-no-outproj](../experiments/exp003-interrupted-no-outproj/) | 无 out_proj 的中间版本 | — | — | — | 中断 |
| exp004 | [exp004-outproj-flash-ckpt](../experiments/exp004-outproj-flash-ckpt/) | +out_proj，flash，ckpt，warm restart（t_mult 配置错误） | 0.6920 | 0.7396 | 16.2 min | 完成 |
| exp005 | [exp005-plain-cosine-outproj](../experiments/exp005-plain-cosine-outproj/) | +out_proj，flash，ckpt，plain cosine，**无 warmup** | 0.6888 | 0.7580 | 15.8 min | 完成 |
| exp006 | [exp006-naive-attention-outproj](../experiments/exp006-naive-attention-outproj/) | 同 exp005，naive attention | 0.6845 | 0.7575 | 33.6 min | 完成 |
| exp007 | [exp007-interrupted-epoch16](../experiments/exp007-interrupted-epoch16/) | naive + bf16 softmax 试验 | — | — | — | 中断 |
| exp008 | [exp008-flash-d384](../experiments/exp008-flash-d384/) | conv d384，256 token，无 warmup | 0.6874 | 0.7624 | 34.9 min | 完成 |
| exp009 | [exp009-d384-patch4](../experiments/exp009-d384-patch4/) | conv d384，64 token（patch4），无 warmup | 0.6665 | 0.7379 | 7.4 min | 完成 |
| exp010（错误版） | [exp010-tmult2-wrong](../experiments/exp010-tmult2-wrong/) | warm restart，t_mult 误设为 2，周期 10/20/40 | 0.6682 | 0.6805 | 7.4 min | 完成 |
| exp010 | [exp010-d384-patch4-warmrestart](../experiments/exp010-d384-patch4-warmrestart/) | 同 exp009，warm restart（t_mult=1） | 0.6873 | 0.7443 | 7.4 min | 完成 |
| **exp011** | [exp011-d384-patch4-warmup300](../experiments/exp011-d384-patch4-warmup300/) | **同 exp009 + warmup 300** | **0.7278** | **0.8546** | 7.3 min | 完成 |
| **exp012** | [exp012-d384-patch4-warmup-warmrestart120](../experiments/exp012-d384-patch4-warmup-warmrestart120/) | 同 exp011 + 周期余弦退火（30 epoch/周期，t_mult=1），120 epoch | **0.7393** | 0.9952 | 22.0 min | 完成 |
| exp013 | [exp013-d384-patch4-warmup-warmrestart60-gelu](../experiments/exp013-d384-patch4-warmup-warmrestart60-gelu/) | 同 exp012，60 epoch，activation 换成 GELU（A/B） | 0.7249 | 0.8921 | 11.3 min | 完成 |
| **exp015** | [exp015-patch4-d256-gelu-warmrestart50](../experiments/exp015-patch4-d256-gelu-warmrestart50/) | 同 exp012，d256、GELU、50 epoch（2×25 周期） | **0.7372** | 0.8091 | **5.6 min** | 完成 |
| **exp016** | [exp016-d256-patch4-gelu-warmrestart100](../experiments/exp016-d256-patch4-gelu-warmrestart100/) | 同 exp015，拉长到 100 epoch（4×25 周期） | **0.7556** | 0.9588 | 10.8 min | 完成 |
| exp017 | [exp017-6layer-d128-patch4-gelu-warmrestart60](../experiments/exp017-6layer-d128-patch4-gelu-warmrestart60/) | 同 exp016，6 层、d128（1.2M）、60 epoch（3×20 周期） | 0.7239 | 0.7336 | 3.8 min | 完成 |
| **exp018** | [exp018-6layer-d128-patch4-gelu-warmrestart120](../experiments/exp018-6layer-d128-patch4-gelu-warmrestart120/) | 同 exp017，拉长到 120 epoch（6×20 周期） | **0.7702** | 0.8465 | 7.2 min | 完成 |
| **exp019** | [exp019-6layer-d128-patch4-gelu-warmrestart200](../experiments/exp019-6layer-d128-patch4-gelu-warmrestart200/) | 同 exp018，拉长到 200 epoch（10×20 周期） | **0.7789** | 0.9386 | 12.1 min | 完成 |
| **exp020** | [exp020-6layer-d128-randaug-mixup-cutmix160](../experiments/exp020-6layer-d128-randaug-mixup-cutmix160/) | 同 exp019，160 epoch + RandAugment + MixUp/CutMix（mix_prob=0.5） | **0.7856** | 0.5763 | 10.0 min | 完成 |
| **exp021** | [exp021-6layer-d128-randaug-mixup-cutmix240](../experiments/exp021-6layer-d128-randaug-mixup-cutmix240/) | 同 exp020，拉长到 240 epoch（12×20 周期） | **0.8150** | 0.6277 | 15.1 min | 完成 |
| **exp022** | [exp022-6layer-d256-randaug-mixup-cutmix240](../experiments/exp022-6layer-d256-randaug-mixup-cutmix240/) | 同 exp021，d_model 128→256（4.75M） | **0.8439** | 0.7262 | 55.1 min | 完成 |
| exp023 | [exp023-6layer-d256-randaugment-only240](../experiments/exp023-6layer-d256-randaugment-only240/) | 同 exp022，但只开 RandAugment，关掉 MixUp/CutMix | 0.8315 | 0.9243 | 52.3 min | 完成 |
| **exp024** | [exp024-6layer-d384-randaug-mixup-cutmix240](../experiments/exp024-6layer-d384-randaug-mixup-cutmix240/) | 同 exp022，d_model 256→384（10.67M） | **0.8637** | 0.7699 | 91.9 min | 完成 |
| **exp025** | [exp025-12layer-d128-bn-stem-randaug-mixup-cutmix240](../experiments/exp025-12layer-d128-bn-stem-randaug-mixup-cutmix240/) | 同 exp024，12 层、d128（2.39M），Conv stem 后加 BatchNorm2d | **0.8981** | 0.7579 | 62.7 min | 完成 |
| **exp026** | [exp026-6layer-d128-bn-stem-randaug-mixup-cutmix240](../experiments/exp026-6layer-d128-bn-stem-randaug-mixup-cutmix240/) | 同 exp025，6 层（1.20M），拆深度贡献 | **0.8827** | 0.7367 | 13.4 min | 完成 |
| **exp027** | [exp027-6layer-d256-bn-stem-randaug-mixup-cutmix240](../experiments/exp027-6layer-d256-bn-stem-randaug-mixup-cutmix240/) | 同 exp026，d_model 128→256（4.75M） | **0.9203** | 0.8051 | 27.1 min | 完成 |
| exp028 | [exp028-6layer-d256-bn-stem-patch2-randaug-mixup-cutmix240](../experiments/exp028-6layer-d256-bn-stem-patch2-randaug-mixup-cutmix240/) | 同 exp027，patch 4→2（256 token） | 0.9007 | 0.8091 | 115.5 min | 完成 |
| **exp029** | [exp029-6layer-d256-bn-stem-randaug-mixup-cutmix300](../experiments/exp029-6layer-d256-bn-stem-randaug-mixup-cutmix300/) | 同 exp027，240→300 epoch（15×20 周期） | **0.9265** | 0.7674 | 34.7 min | 完成 |
| exp030 | [exp030-6layer-d256-bn-stem-randaug-mixup-cutmix240-cosine](../experiments/exp030-6layer-d256-bn-stem-randaug-mixup-cutmix240-cosine/) | 同 exp027，调度换成单周期 cosine（无重启） | 0.9205 | 0.8184 | 27.0 min | 完成 |
| **exp031** | [exp031-6layer-d384-h12-bn-stem-randaug-mixup-cutmix-cosine300](../experiments/exp031-6layer-d384-h12-bn-stem-randaug-mixup-cutmix-cosine300/) | 同 exp029，d384、12 head（head_dim 32）、单周期 cosine、300 epoch | **0.9404** | 0.7982 | 62.4 min | 完成 |
| exp032 | [exp032-6layer-d256-bn-stem-cosine240-label-smoothing](../experiments/exp032-6layer-d256-bn-stem-cosine240-label-smoothing/) | 同 exp030，+ label smoothing 0.1 | 0.9220 | 0.8200 | 27.0 min | 完成 |
| exp033 | [exp033-6layer-d256-bn-stem-cosine240-ls-no-mixup](../experiments/exp033-6layer-d256-bn-stem-cosine240-ls-no-mixup/) | 同 exp032，关掉 MixUp/CutMix | 0.9018 | 0.9731 | 20.3 min | 完成 |
| **exp034** | [exp034-6layer-d256-bn-stem-cosine240-lr5e4-warmup10ep](../experiments/exp034-6layer-d256-bn-stem-cosine240-lr5e4-warmup10ep/) | 同 exp032，lr 3e-4→5e-4、warmup 300 步→10 epoch | **0.9313** | 0.8323 | 20.1 min | 完成 |
| exp035 | [exp035-6layer-d256-bn-stem-cosine240-lr5e4-etaMin1e5](../experiments/exp035-6layer-d256-bn-stem-cosine240-lr5e4-etaMin1e5/) | 同 exp034，eta_min 1e-6→1e-5 | 0.9313 | 0.8331 | 19.8 min | 完成 |
| exp036 | [exp036-6layer-d256-bn-stem-cosine240-lr5e4-warmup20ep-etaMin1e5](../experiments/exp036-6layer-d256-bn-stem-cosine240-lr5e4-warmup20ep-etaMin1e5/) | 同 exp035，warmup 10→20 epoch | 0.9304 | 0.8325 | 19.7 min | 完成 |
| exp037 | [exp037-6layer-d256-residual-stem-cosine240](../experiments/exp037-6layer-d256-residual-stem-cosine240/) | 同 exp035，Conv stem 换成「Conv(s=4) → BN → GELU → 1×1 残差块 → 1×1 投影」 | 0.9088 | 0.8299 | 20.3 min | 完成 |
| exp038 | [exp038-6layer-d256-two-stage-stem-nores-cosine240](../experiments/exp038-6layer-d256-two-stage-stem-nores-cosine240/) | 同 exp035，stem 换成两层 stride-2（3→128→256），无残差 | 0.9291 | 0.8422 | 22.0 min | 完成 |
| exp039 | [exp039-7layer-d192-h6-bn-stem-cosine240](../experiments/exp039-7layer-d192-h6-bn-stem-cosine240/) | 同 exp035，d192、7 层、6 head（head_dim 32，3.13M） | 0.9227 | 0.8212 | 16.6 min | 完成 |
| exp040 | [exp040-9layer-d192-h6-bn-stem-cosine240](../experiments/exp040-9layer-d192-h6-bn-stem-cosine240/) | 同 exp039，9 层（4.02M） | 0.9295 | 0.8266 | 21.2 min | 完成 |
| exp041 | [exp041-9layer-d192-h6-mixup-off-last40](../experiments/exp041-9layer-d192-h6-mixup-off-last40/) | 同 exp040，最后 40 epoch 关 MixUp/CutMix（mixup_off_epoch=201） | 0.9265 | 0.9703 | 70.7 min | 完成 |
| exp042 | [exp042-9layer-d192-h6-mixupoff40-etaMin1e6](../experiments/exp042-9layer-d192-h6-mixupoff40-etaMin1e6/) | 同 exp041，eta_min 1e-5→1e-6 | 0.9293 | 0.9686 | 21.0 min | 完成 |
| **exp043** | [exp043-9layer-d192-cct-stem](../experiments/exp043-9layer-d192-cct-stem/) | 同 exp040，stem 换成 CCT tokenizer（Conv(k3,s1)→BN→ReLU→MaxPool→256 token） | **0.9413** | 0.8531 | 76.3 min | 完成 |
| **exp044** | [exp044-9layer-d192-cct-stem-300ep](../experiments/exp044-9layer-d192-cct-stem-300ep/) | 同 exp043，240→300 epoch | **0.9480** | 0.8005 | 95.0 min | 完成 |
| **exp045** | [exp045-9layer-d192-cct-stem-gqa3-300ep](../experiments/exp045-9layer-d192-cct-stem-gqa3-300ep/) | 同 exp044，MHA→GQA，n_kv_head=3（3.68M） | **0.9484** | 0.8013 | 93.8 min | 完成 |
| **exp046** | [exp046-9layer-d192-cct-stem-gqa3-seqpool-300ep](../experiments/exp046-9layer-d192-cct-stem-gqa3-seqpool-300ep/) | 同 exp045，mean pool→SeqPool（可学习加权池化） | **0.9522** | 0.8048 | 97.5 min | 完成 |
| exp047 | [exp047-9layer-d192-cct-stem-gqa3-seqpool-ffn2-300ep](../experiments/exp047-9layer-d192-cct-stem-gqa3-seqpool-ffn2-300ep/) | 同 exp046，FFN 4×→2×（2.35M） | 0.9474 | 0.8012 | 78.5 min | 完成 |
| exp048 | [exp048-9layer-d192-cct-stem-gqa3-seqpool-cifarnorm-300ep](../experiments/exp048-9layer-d192-cct-stem-gqa3-seqpool-cifarnorm-300ep/) | 同 exp046，+ CIFAR mean/std 归一化 | 0.9520 | 0.8035 | 95.6 min | 完成 |
| exp014 | [exp014-patch2-d256-gelu-warmrestart50](../experiments/exp014-patch2-d256-gelu-warmrestart50/) | 同 exp015，但 patch2（256 token），停在 epoch 32 | 0.6575@32 | 0.6363 | — | 中断 |

复现用配置在 `cfg/` 下（exp005 起）：

| 实验 | model config | train config |
|---|---|---|
| exp005 | `cfg/exp005-model.json` | `cfg/exp005-train.json` |
| exp006 | `cfg/exp006-model.json` | `cfg/exp006-train.json` |
| exp007 | `cfg/exp007-model.json` | `cfg/exp007-train.json` |
| exp008 | `cfg/exp008-model.json` | `cfg/exp008-train.json` |
| exp009 | `cfg/exp009-model.json` | `cfg/exp009-train.json` |
| exp010 | `cfg/exp010-model.json` | `cfg/exp010-train.json` |
| exp011 | `cfg/exp011-model.json` | `cfg/exp011-train.json` |
| exp012 | `cfg/exp012-model.json` | `cfg/exp012-train.json` |
| exp013 | `cfg/exp013-model.json` | `cfg/exp013-train.json` |
| exp014 | `cfg/exp014-model.json` | `cfg/exp014-train.json` |
| exp015 | `cfg/exp015-model.json` | `cfg/exp015-train.json` |
| exp016 | `cfg/exp016-model.json` | `cfg/exp016-train.json` |
| exp017 | `cfg/exp017-model.json` | `cfg/exp017-train.json` |
| exp018 | `cfg/exp018-model.json` | `cfg/exp018-train.json` |
| exp019 | `cfg/exp019-model.json` | `cfg/exp019-train.json` |
| exp020 | `cfg/exp020-model.json` | `cfg/exp020-train.json` |
| exp021 | `cfg/exp021-model.json` | `cfg/exp021-train.json` |
| exp022 | `cfg/exp022-model.json` | `cfg/exp022-train.json` |
| exp023 | `cfg/exp023-model.json` | `cfg/exp023-train.json` |
| exp024 | `cfg/exp024-model.json` | `cfg/exp024-train.json` |
| exp025 | `cfg/exp025-model.json` | `cfg/exp025-train.json` |
| exp026 | `cfg/exp026-model.json` | `cfg/exp026-train.json` |
| exp027 | `cfg/exp027-model.json` | `cfg/exp027-train.json` |
| exp028 | `cfg/exp028-model.json` | `cfg/exp028-train.json` |
| exp029 | `cfg/exp029-model.json` | `cfg/exp029-train.json` |
| exp030 | `cfg/exp030-model.json` | `cfg/exp030-train.json` |
| exp031 | `cfg/exp031-model.json` | `cfg/exp031-train.json` |
| exp032 | `cfg/exp032-model.json` | `cfg/exp032-train.json` |
| exp033 | `cfg/exp033-model.json` | `cfg/exp033-train.json` |
| exp034 | `cfg/exp034-model.json` | `cfg/exp034-train.json` |
| exp035 | `cfg/exp035-model.json` | `cfg/exp035-train.json` |
| exp036 | `cfg/exp036-model.json` | `cfg/exp036-train.json` |
| exp037 | `cfg/exp037-model.json` | `cfg/exp037-train.json` |
| exp038 | `cfg/exp038-model.json` | `cfg/exp038-train.json` |
| exp039 | `cfg/exp039-model.json` | `cfg/exp039-train.json` |
| exp040 | `cfg/exp040-model.json` | `cfg/exp040-train.json` |
| exp041 | `cfg/exp041-model.json` | `cfg/exp041-train.json` |
| exp042 | `cfg/exp042-model.json` | `cfg/exp042-train.json` |
| exp043 | `cfg/exp043-model.json` | `cfg/exp043-train.json` |
| exp044 | `cfg/exp044-model.json` | `cfg/exp044-train.json` |
| exp045 | `cfg/exp045-model.json` | `cfg/exp045-train.json` |
| exp046 | `cfg/exp046-model.json` | `cfg/exp046-train.json` |
| exp047 | `cfg/exp047-model.json` | `cfg/exp047-train.json` |
| exp048 | `cfg/exp048-model.json` | `cfg/exp048-train.json` |

## 怎么跑

```bash
python train.py --model-config cfg/exp011-model.json \
                --train-config cfg/exp011-train.json
```

## 关键结论

- **exp046 是当前最好**：9L d192 + CCT tokenizer + GQA(3 KV head) + **SeqPool（可学习加权池化）** + 300 epoch，**0.9522**（@295），3.68M 参数，97.5 分钟。比同配方 mean pool 的 exp045（0.9484）高 **0.38 pt**（约 1.5σ，方向可信但不算强显著），代价只有 193 个参数和 4 分钟。
- **CIFAR mean/std 归一化：不改终点，只加速前期**：exp048（+归一化）0.9520 vs exp046（无归一化）0.9522，best 与最后 20 epoch 均值（0.9506 vs 0.9508）完全打平；但前 40 epoch 领先 2.8 pt（epoch 20: 0.7918 vs 0.7639），收敛更快。**BN stem 已经把尺度问题解决了，输入归一化在这个配方下是冗余的。**
- **FFN 4× 是必要的，砍半要付 0.48 pt**：exp047（FFN 2×，2.35M）0.9474 vs exp046（FFN 4×，3.68M）0.9522。参数省 36%、时间省 20%（78.5 vs 97.5 分钟），但最后 20 epoch 均值 0.9458 vs 0.9508，差 0.50 pt（约 2σ）。**如果只看性价比，2.35M/78 分钟的 0.9474 更划算；要冲最高分就保留 FFN 4×。**
- **SeqPool 的收益稳定但幅度小**：epoch 240 之后每个 20-epoch 窗口都比 exp045 高 0.34~0.41 pt；前 40 epoch 一度落后 1.6 pt、epoch 80~120 又领先 1.9 pt，属于波动区。**它不是杠杆，是免费的收尾优化**——用可学习的 token 权重代替等权平均，和 CCT 原论文的设计一致。
- **exp045 是 GQA 版本**：0.9484（@288），3.68M，93.8 分钟；与 MHA 的 exp044（0.9480，4.01M）统计打平，参数少 8.3%。
- **CCT tokenizer 是 +1.18 pt 的结构收益**：同 9L d192、同 240 ep，exp040（默认 8×8 stem，64 token）0.9295 → exp043（CCT stem，256 token）0.9413。前期优势巨大（epoch 20 时 +5.8 pt），后期收窄到 +1.3 pt。注意这组同时改了「stem 结构」和「token 数（64→256）」，两者贡献还没拆开；但 exp028（patch2、256 token、弱 stem）是负收益，说明收益主要来自 stem 结构而非 token 数。
- **CCT stem 也吃训练时长**：exp043（240 ep）0.9413 → exp044（300 ep）0.9480，**+0.67 pt**，和默认 stem 的 240→300（+0.62 pt）几乎一样——说明这个配方的收敛曲线形状没变，只是整体上移了。
- **绕回 SOTA**：exp044 的 94.80% 已经接近 CCT-7/3×1 在 300 epoch 的水平（96.53），差距缩到 1.7 pt，剩下的主要是 SeqPool、MLP ratio 2、DropPath 和 CIFAR mean/std 归一化。

- **lr 5e-4 + 10 epoch warmup 是目前最便宜的一大步**：exp034（0.9313）比 exp032（同配置、lr 3e-4、warmup 1.5 ep，0.9220）高 **+0.93 pt**（约 3.2σ），而且因为 compile 稳定，用时反而只有 20.1 分钟。前 20 epoch 明显更慢（epoch 10 时 0.564 vs 0.680），epoch 40 起反超，之后全程领先约 1 pt。
- **eta_min 和 warmup 长度都已饱和**：exp035（eta_min 1e-5）与 exp034（1e-6）best 相同（0.9313），最后 20 epoch 均值差 0.04 pt；exp036（warmup 20 ep）0.9304，比 exp035（warmup 10 ep）低 0.09 pt、最后 20 epoch 均值低 0.12 pt，都在噪声内。**10 epoch warmup + eta_min 1e-6 是这个配方的合适值，不必再试更长的 warmup 或更高的下限。**
- **末段关 MixUp 是负收益，降低 eta_min 救不回来**：exp041（最后 40 epoch 关混合，eta_min 1e-5）0.9265、exp042（同配方，eta_min 1e-6）0.9293，对照 exp040（全程混合）0.9295。**三者全部落在 0.927~0.930，差异都在噪声内**；关混合的唯一稳定效果是 train_acc 从 0.74 跳到 0.96~0.97，test 一点没涨。CCT 的 `mixup_off_epoch` 技巧在这个模型上不成立——它的前提是最后阶段已有大量"干净数据"训练时间，而不是在 lr 还很高的 40 个 epoch 里临时关掉。
- **同参数量下宽度仍胜过深度**：exp040（9L d192、4.02M）0.9295 vs exp035（6L d256、4.75M）0.9313，差 0.18 pt（<0.5σ，算打平）；exp039（7L d192、3.13M）0.9227，比 exp035 低 0.86 pt，但换个角度看，**它用 34% 更少的参数、17% 更少的时间只损失 0.86 pt**，是当前性价比最高的"小模型"选项。深度从 7→9 层加 0.9M 参数换来 +0.68 pt，和宽度的回报率差不多。
- **更重的 stem 反而更差**：exp037（Conv(s=4)+BN → 1×1 残差块 → 1×1 投影，4.81M）只有 0.9088，比 exp035（单层 Conv+BN，4.75M）低 **2.25 pt**，而两者 train_acc 终点几乎相同（0.8299 vs 0.8331）。多出来的 stem 参数没有带来容量，反而改变了优化路径——**在已经用 BN 的 stem 上继续加深度，是负收益**。
- **两段下采样本身无损**：exp038（两层 stride-2：3→128→256，无残差）0.9291 vs exp035（单层 stride-4）0.9313，差 **0.22 pt**（约 0.7σ），在噪声内。中间 16×16 分辨率没有额外价值；**stem 的收益全部来自 BN 和 Conv 本身，结构再复杂也换不来精度**。这两组合起来说明：exp037 掉的 2.25 pt 来自 1×1 残差块，而不是下采样方式。
- **exp031 不再是最好**：6L d384（10.7M）+ 12 head + BN stem + 单周期 cosine + 300 epoch，0.9404（@282），62.4 分钟。已被 exp044（4.01M、0.9480、95 分钟）超过 0.76 pt；它用的仍是旧 lr 3e-4，把 5e-4 + 10 ep warmup 叠上去也许还能再涨，但性价比已经不如 CCT stem 路线。
- **MixUp/CutMix 是当前配方不可省的一环**：exp033（关掉混合、保留 LS 0.1）只有 0.9018，比 exp032（0.9220）低 **2.02 pt**，也比 exp030（0.9205）低 **1.87 pt**。关掉后 train_acc 冲到 0.9731、test 停在 0.902——**label smoothing 的软目标强度远不足以替代 MixUp/CutMix 的图像级正则**。这是当前配方下对 MixUp/CutMix 的干净重测（旧结论 +1.24 pt 来自无 BN 时代）。
- **label smoothing 在 MixUp 之上几乎为零**：exp032（+LS）0.9220 vs exp030（无 LS）0.9205，**+0.15 pt**，在噪声内（约 0.5σ）。最后 20 epoch 均值只高 0.11 pt。可以把 LS 当成便宜的可选项，但不是杠杆。
- **宽度在有 BN 时仍是正收益**：d256→d384（同 6L、同 300 ep、cosine）0.9265 → 0.9404，**+1.39 pt**；参数 4.75M → 10.67M，时间 34.7 → 62.4 分钟。
- **exp031 的收敛曲线仍在爬**：后半程每 20 epoch 窗口最好成绩 0.9353 → 0.9367 → 0.9388 → 0.9395 → 0.9404，仍在缓慢上涨（每窗口约 +0.2~0.4 pt），300 epoch 还不是硬平台，但斜率明显小于 d256。test loss 0.2232，train_acc 0.798，仍不过拟合。
- **exp029 是 240~300 区间 d256 的最好**：exp027 配方拉到 300 epoch，**0.9265**（@300，final 同为 0.9265），34.7 分钟。比 240 epoch 的 exp027（0.9203）高 **0.62 pt**（约 2.3σ），但边际收益已明显衰减：cycle 13/14/15 分别是 0.9248 / 0.9243 / 0.9265，每周期约 +0.2 pt 且不再单调。
- **单周期 cosine ≈ warm restart**：exp030（单周期，0.9205 @215）vs exp027（warm restart，0.9203 @240），差 0.02 pt，完全在噪声内。但过程不同：单周期全程平滑爬升、每 20 epoch 窗口都新鲜；warm restart 每次重启掉 4~5 pt、约 10 epoch 才爬回。**如果只看终点，重启没有收益；如果想在中途做 checkpoint 集成（snapshot ensemble），重启仍然有价值。**
- **前 240 epoch 与 exp027 逐点一致**：两条曲线完全重合，说明加 `random.seed` 后训练已逐位可复现，exp029 是干净的「只加 epoch」对照。
- **exp027 是当前最好**：6L d256（4.75M）+ BN stem + 全增强，240 epoch 到 **0.9203**，27.1 分钟；比 d128 的 exp026（0.8827）高 **3.76 pt**，比无 BN 的 exp022（0.8439）高 **7.64 pt**。
- **加 BN 后宽度收益反而变大**：无 BN 时 d128→d256 值 +2.89 pt（exp021→exp022），有 BN 后值 **+3.76 pt**（exp026→exp027）。之前“宽度收益递减”的结论只适用于无 BN 的坏条件；stem 归一化修好后，宽度又能兑现了。
- **BN 仍是最大单项**：同为 6L d256、4.75M 参数，exp022（无 BN）0.8439 → exp027（有 BN）**0.9203**，**+7.64 pt**，且 exp027 每 epoch 6.6 秒 vs exp022 13.1 秒——BN 让模型又快又准。
- **BatchNorm stem 是最大的单项杠杆**：同为 6L d128、1.20M 参数，加 BN 后 exp021 0.8150 → exp026 **0.8827**，**+6.77 pt**。train_acc 0.628 → 0.737，test loss 0.554 → 0.358。
- **深度在 BN 之上再加 +1.54 pt**：12L d128 + BN（exp025，2.39M）0.8981 vs 6L d128 + BN（exp026，1.20M）0.8827；但都输给 6L d256 + BN 的 0.9203——**在 BN 条件下，宽度比深度更划算**（2.39M/62.7min vs 4.75M/27.1min）。
- **exp027 还在涨**：十二个周期末 0.7602 → 0.8119 → 0.8470 → 0.8678 → 0.8837 → 0.8913 → 0.8978 → 0.9046 → 0.9100 → 0.9145 → 0.9176 → 0.9203，最后一个周期 +0.27 pt；test loss 0.2675，train_acc 0.8051，过拟合仍轻。继续拉长 epoch 或再加宽度都还有空间。
- **patch2 在有 BN 的条件下仍不划算**：exp028（256 token）0.9007 vs exp027（64 token）0.9203，**−1.96 pt**，而且每 epoch 28.9 秒 vs 6.6 秒（4.4 倍慢），总用时 115.5 分钟 vs 27.1 分钟。整个训练过程 patch2 每个周期都落后 1.1~2.1 pt，train_acc 曲线几乎重合——**多出来的 4 倍 token 没有带来可用的信息增量**，64 token（patch4）足够。
- **两条曲线都还在涨**：d256 十二个周期末最好成绩 0.6025 → 0.6650 → 0.7283 → 0.7685 → 0.7889 → 0.8057 → 0.8163 → 0.8254 → 0.8306 → 0.8388 → 0.8399 → 0.8439，最后一个周期 +0.4 pt。继续拉长仍有空间，但 d256 的训练成本已经很高。
- **exp021 是 d128 的最好**：0.8150，15.1 分钟；d256 用 3.7 倍时间换 2.89 pt。
- **增强 + 长训练是主因**：exp020（160 ep）0.7856 → exp021（240 ep）0.8150 → exp022（d256、240 ep）0.8439；无增强的 exp019 只有 0.7789。
- **小模型缺的是 epoch，不是容量**：exp017（60）0.7239 → exp018（120）0.7702 → exp019（200）0.7789；加增强后 exp021（240）到 0.8150。
- **exp018 是 120 epoch 的效率点**：0.7702，7.2 分钟；比 exp016（0.7556，6.3M、10.8 分钟）高 1.46 pt、参数少 5 倍。
- **exp015 是 50 epoch 下的最佳性价比**：0.7372，5.6 分钟；拉到 100 epoch（exp016）后 +1.84 pt 到 0.7556。
- **patch2 不划算**：同 d256/GELU/调度，exp014（patch2，256 token）在每个 epoch 都落后 patch4 1.4~10.5 pt，而且每 epoch 24 秒 vs 6.6 秒。细粒度 token 在这个数据/模型规模下没有回报。
- **d256 比 d384 更合适**：两个周期结束时，exp015（d256 GELU）0.7372 @50，exp013（d384 GELU）0.7227 @60 / best 0.7249，exp012（d384 ReLU）0.7354 @60；拉到 4 个周期后 exp016 到 0.7556，而 exp012 的 4 个周期停在 0.7393。d256 的余量更大。
- **exp012 已被超越**：0.7393（120 epoch，warmup + 周期余弦退火），train_acc 0.9952；exp016 用一半时间、不到一半参数做到 0.7556，但 train_acc 也升到 0.9588，过拟合重新出现——下一个杠杆是强增强。
- **同预算下 ReLU 优于 GELU（仅 d384）**：60 epoch 的干净 A/B（exp012 前 60 vs exp013），ReLU 0.7354、GELU 0.7249，差 1.05 pt。但 d256+GELU 的 exp015/exp016 已明显超过两者，说明宽度和激活有交互，不能单独外推。
- **40 epoch 预算下 exp011 最好**：0.7278，比 exp001 高 1.85 pt，训练只要 7.3 分钟。
- **中途集体变差的原因是丢了 warmup**，不是 conv、flash、bf16 softmax 或 d_model。
  完整证据链见 [warmup_and_the_regression_2026-12-13.md](warmup_and_the_regression_2026-12-13.md)
  （[HTML 版](warmup_and_the_regression_2026-12-13.html)）。
- warm restart 在 40 epoch 预算下无收益，适合 100 epoch 以上的长训练。
- flash attention 与 naive 精度等价（0.93σ），只赢速度和显存（2.1× 快，省 1.8 GB）。

## 其他文档

- [cifar10_sota_comparison_2026-12-16.md](cifar10_sota_comparison_2026-12-16.md) — **exp046 与 CIFAR-10 SOTA 的对比**：同量级从零训练差 CCT-7/3×1（300 ep）1.3 pt，逐项拆解剩余差距（归一化、AutoAugment 强度递增、DropPath、Post-LN），并说明预训练/5000 epoch 属于不同赛道。
- [effective_improvements_2026-12-14.md](effective_improvements_2026-12-14.md) — **哪些改进真的有效**：把 exp001~exp028 的干净对照汇总成一张增益排行榜（BN stem +7.6 pt、warmup +6.1 pt、增强 +1.2~3.6 pt、patch2 −2 pt 等），附可信度、代价和「怎么读这些数字」。
- [cosine_lr_schedule_2026-12-14.html](cosine_lr_schedule_2026-12-14.html) — **lr 的余弦衰减公式**：plain cosine 与 warm restart 的统一公式、warmup 拼接、与 exp027/exp030 实测对账（源稿 `_2026-12-14.md`）。
- [label_smoothing_loss_signal_2026-12-14.html](label_smoothing_loss_signal_2026-12-14.html) — **LS 的 loss 惩罚/梯度信号是否比 one-hot 更大**：loss 恒更大（$p_y>1/K$）、梯度有驻点 $p_y=0.91$；附 exp030 vs exp032 实测与 mixup 下限表（源稿 `_2026-12-14.md`）。
- [kv_cache_streaming_design_2026-12-15.html](kv_cache_streaming_design_2026-12-15.html) — **给 `TransformerBlockFlash` 加 KV cache 的接口设计**：为什么在 block 层加 `forward_inference`、为什么解码时 `is_causal=True` 会错（实测误差 1.15 vs 3.6e-7）、cache 为什么该作为参数而不是 `self` 状态（源稿 `_2026-12-15.md`）。
- [transformer_block_efficiency_2026-12-12.md](transformer_block_efficiency_2026-12-12.md) — attention 实现与显存/速度对比。
- [warmup_and_adamw_2026-12-13.html](warmup_and_adamw_2026-12-13.html) — warmup 与 AdamW 的关系专题（把归一化步幅、第 1 步的 v、warmup 的作用串起来）。
