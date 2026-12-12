# TransformerBlock 的计算与显存效率笔记

> 对象：`model/transformer_block.py`——不用 FlashAttention 的参考实现。  
> 场景：CIFAR-10 分类，`B=256`，`T=256`（32×32 图，patch=2），`d_model=256`，`n_head=8`，attention dropout=0.1，bf16 autocast。  
> 日期：2026-12-12。  
> 范围：只讨论非 FlashAttention 的改进。

---

## 0. 一句话版本

这个 block 在 eager 模式下的效率问题，几乎都出在一张 `[B, H, T, T]` 的注意力分数表上：它太大（每层 256 MiB），而 PyTorch 的混合精度规则又让 softmax 把它复制成 fp32（512 MiB），之后的 dropout 继续在 fp32 上跑，最后再转回 bf16。修掉这条 dtype 往返链，eager 下快约 25%、显存省约 30%。

但如果训练时开了 `torch.compile`（`train.py` 默认就开），Inductor 已经把这些小算子融合掉了，上面这些微调基本看不到收益。所以要不要改，取决于这个文件拿来做什么：只是 `--backend naive` 的对照基线，就不必动；要作为独立可用的 eager 参考实现（教学、调试、无 compile 环境），就值得改。

---

## 1. 这个 block 在算什么

输入是一批 token：

```text
x: [B, T, d_model]
```

每个 block 做两件事，各带一条残差：

```text
h = x + Attention(Norm(x))
y = h + FFN(Norm(h))
```

其中 Attention 是：

```text
Q = xW_q,  K = xW_k,  V = xW_v          # 三个线性投影
S = Q·Kᵀ / √d_h                          # 每个 head 一张 [T, T] 分数表
P = softmax(S, dim=-1)                   # 概率表
H = P·V                                  # 每个 head 的输出
out = W_o · concat(heads)                # 拼回 d_model，再过 out_proj
```

FFN 是两层线性加激活：

```text
FFN(x) = W₂ · act(W₁ · x),   中间维度 4×d_model
```

这里有一个很容易被忽略的事实：**attention 里最大的张量不是 Q/K/V，也不是输入，而是 S 和 P**。它们的大小是 `B × H × T × T`，跟 `d_model` 无关：

- `d_model` 翻倍，这张表不变；
- `T` 翻倍，这张表大 4 倍。

所以后面所有讨论，基本都围着这张表转。

---

## 2. 怎么量出来的

为了避免"感觉快了"，我们用同一个 block 做体检：

- 单独一个 `TransformerBlock`，只跑 forward + backward；
- `B=256, T=256, d_model=256, n_head=8, dropout=0.1`；
- 外面套 `torch.autocast("cuda", dtype=torch.bfloat16)`，跟训练一致；
- 先 warmup 几轮，再计时，取平均/中位数；
- 显存用 `torch.cuda.max_memory_allocated()` 读峰值；
- eager 和 `torch.compile` 各测一遍。

> 测量说明：跑这些数字时，同一张 GPU 上还有 `exp004` 的训练任务在占着（利用率 100%）。所以**绝对毫秒数偏高，小差异不可信**；显存是进程内统计，数字可信；A/B 对比尽量交替进行，看方向比看绝对值靠谱。等 GPU 空下来后复测一次会更干净。

---

## 3. 主角：一张 1.34 亿个数的表

代入实际配置 `B=256, H=8, T=256`：

```text
元素数 = B · H · T · T = 256 × 8 × 256 × 256 = 134,217,728
```

换算成显存：

| dtype | 单张表大小 |
|---|---|
| bf16 | 256 MiB |
| fp32 | 512 MiB |
| bool（mask） | 128 MiB |

每层一张，模型有 8 层。可以把它想成：**每层都在显存里摊开一张 256 MiB 的 Excel 表**。后面那些看似不起眼的"类型转换"，其实都是在复印这张表。

---

## 4. 最大的坑：softmax 在 autocast 下偷偷变成 fp32

### 4.1 机制

bf16 混合精度并不是"所有算子都用 bf16"。PyTorch 维护了一份白名单：名单里的算子为了数值稳定会用 fp32 计算，softmax、LayerNorm 都在名单里。于是 eager 路径变成这样：

```text
matmul(q, kᵀ)        → bf16    S
S * scale            → bf16    S'
softmax(S')          → fp32    P        ← 坑从这开始
dropout(P)           → fp32    P'
cast(P', bf16)       → bf16    P''      ← 又转回去，才能进 P·V
matmul(P'', v)       → bf16
```

我直接探过 dtype：默认的 `F.softmax` 在 autocast 下返回 `float32`；只有显式传 `dtype=torch.bfloat16` 才返回 `bfloat16`。

换句话说：一张 512 MiB 的 fp32 表被造出来，dropout 又在上面跑了一遍，最后还要再复制回 bf16。

### 4.2 代价

对一个 block 做 profile，耗时大头依次是：

| 环节 | 时间 | 说明 |
|---|---|---|
| 两个方向的全表 dtype 转换 | 15.5 ms | `converting_copy`，bf16↔fp32 |
| dropout 前反向 | 8.3 ms | 因为概率表是 fp32 |
| softmax 前反向 | 6.2 ms | 同上 |
| GEMM（所有线性层 + QK + PV） | ~22 ms | 这部分是正常的 |

这三项加起来约 30 ms，占整个 block 72 ms 的 42%。也就是说，**接近一半的时间不是在算，而是在搬这张表**。

显存侧同理：softmax 输出 fp32（512 MiB）+ dropout 输出 fp32（512 MiB）+ bool mask（128 MiB），而 bf16 版本每张都减半。

### 4.3 怎么改

一行就够：

```python
p = F.softmax(s, dim=-1, dtype=torch.bfloat16)
```

或者更保守一点，只在这个算子局部关掉 autocast，让它按输入的 dtype 算（bf16 训练下是 bf16，纯 fp32 训练下仍然是 fp32）：

```python
with torch.autocast(device_type=x.device.type, enabled=False):
    p = F.softmax(s, dim=-1)
```

第二种写法不依赖"当前一定是 bf16 训练"，移植性更好。

### 4.4 精度会不会出问题

不会。bf16 版本的 softmax kernel 内部仍然是 **float 累加**（从 kernel 模板看是 `softmax_warp_forward<BFloat16, BFloat16, float>`），只是存储用 bf16。也就是说：算的时候还是 float，省的只是"写回显存"的位宽。

我做过一次单次对照：

- block 输出最大绝对误差 0.008，当时输出最大值 5.17，相对误差约 0.16%；
- 概率最大绝对误差 6e-5，平均概率是 3.9e-3。

对 bf16 训练来说，这点误差淹没在正常噪声里。

### 4.5 效果

| 版本 | eager 时间 | eager 峰值显存 |
|---|---|---|
| 现状 | 71 ms | 2.47 GiB |
| softmax 固定 bf16 | 53 ms | 1.72 GiB |
| 再加 q 预缩放（下一节） | 49 ms | 1.72 GiB |

---

## 5. 第二个坑：scale 乘在整张表上

现在的写法是：

```python
attention_score = torch.matmul(q, k.transpose(-2, -1)) * self.scale_dot_coeff
```

这一步会对 `[B, H, T, T]` 做一次全表乘法：读 256 MiB、写 256 MiB、再申请一张临时表。可这个系数完全可以提前乘到 q 上：

```python
q = q * self.scale_dot_coeff
attention_score = torch.matmul(q, k.transpose(-2, -1))
```

`q` 只有 `[B, H, T, d_h]`，在 `T=256, d_h=32` 时小 8 倍。

更彻底的做法是把系数折进 `q_proj` 的 weight 和 bias（数学上完全等价，因为线性投影可以吸收常数因子）。不过这会改变 checkpoint 的语义：载入旧权重时要先做一次变换，否则会重复缩放。所以建议要么运行时乘 q，要么在明确的 load-time 转换里做，别在 `__init__` 里悄悄折。

实测：在 softmax 修复的基础上再快 6%（52.3 → 49.3 ms）。

---

## 6. dropout 的连带账

attention dropout 作用在概率表上。概率表是 fp32 时，dropout 也是 fp32，还会额外生成一张 bool mask（128 MiB）。

修复第 4 节之后，dropout 自动回到 bf16，这一步不用单独改。如果质量允许，把 `attention_dropout` 设为 0 还能再省掉 mask 和几个 kernel——但这是训练策略问题，不是代码问题，这里只提一句。

---

## 7. causal mask 只在 causal=True 时出现

当前分类配置是 `causal=False`，所以这一条不影响现有训练。

如果以后训练 causal 模型，现在的写法是每层每次 forward 都用 `torch.triu(torch.ones(...))` 造一张 `[T, T]` 的 mask。`T=256` 时只有 64 KiB，不痛，但每层重复造没必要。可以缓存成 non-persistent buffer，按需切片。

---

## 8. 试过、但没用的两件事

写下来是为了避免以后重复踩坑。

### 8.1 把 5D reshape 改成 4D view

`qkv_proj` 里把 `[B, T, H, d_h]` 转成 `[B, n_kv_head, G, T, d_h]` 用了 `reshape`，在非连续张量上会产生拷贝，一层三份。直觉上应该改成 view 版本省掉。

实测：4D view 版本 72.6 ms，原版 70.9 ms，峰值显存完全一样。**没有收益**。大概率是因为后面的 matmul 自己也要做一次布局整理，省下来的拷贝又在别处补回去了。

### 8.2 把 q/k/v 三个 Linear 融成一个 GEMM

理论上可以把三个 `[d_model, d_model]` 的权重拼成 `[3·d_model, d_model]`，读一次 x 而不是三次，kernel launch 也从三次变一次。

实测：三个独立 Linear 11.5 ms，融合版 11.8 ms。**没有收益**。这个尺寸下 GEMM 不是带宽瓶颈，融合省下的那点读取被别的开销吃掉了。

结论：这两个"看起来该优化"的点，别花时间。

---

## 9. 为什么在 torch.compile 下这些都不明显

`torch.compile` 的 Inductor 后端会把 elementwise 算子（乘 scale、mask、cast、dropout 的缩放）融合进相邻的 Triton kernel，还会做内存复用。结果就是：

| 版本 | compile 时间 | compile 峰值显存 |
|---|---|---|
| 现状 | 39–42 ms | 1.42 GiB |
| softmax bf16 + q 预缩放 | 38–39 ms | 1.42 GiB |
| FlashAttention block（参考） | 29 ms | — |

也就是说：**eager 下的 30% 收益，在 compile 下只剩几个百分点，而且落在噪声范围内**。

与此同时，compile 本身已经把 block 从 71 ms 拉到 40 ms 左右（1.7–1.8×）——这才是最大的一笔非 flash 优化，而它在 `train.py` 里已经默认开启。

所以策略很清楚：

- 如果 `--backend naive` 只是用来做对照实验，**不必为它做微优化**；
- 如果这个文件要作为独立可用的 eager 参考实现（教学、调试、没有 compile 的环境），那第 4、5 节的改动值得做，一行换 30%。

---

## 10. 换个视角：attention 其实不是计算大头

按 FLOPs 给一个 block 记账（per forward）：

| 项 | GFLOP | 占比 |
|---|---:|---:|
| FFN（两层线性） | 68.7 | 57% |
| QKV 投影 | 25.8 | 21% |
| out_proj | 8.6 | 7% |
| QKᵀ | 8.6 | 7% |
| PV | 8.6 | 7% |
| **合计** | **120.3** | **100%** |

attention 的核心乘加只占 **14%**。由此可以推出几件事：

1. 不用 flash 的话，就算把 attention 数学优化到零，FLOPs 上限也只省 14%。
2. 时间上的差距比 FLOPs 占比更大（compile 下 naive 41.6 ms vs flash 29.4 ms），差的主要是 `T×T` 表的搬运和 softmax/dropout，不是乘加。
3. **GQA 救不了 score 表**：在这个实现里，GQA 只缩小 k/v 投影，S 和 P 仍然是 `[B, H, T, T]`。别指望它省 attention 显存。

这也解释了为什么"优化这个文件"的天花板不高：真正的大头 FFN 和投影已经是 cuBLASLt 的高效 GEMM，能动的只有那张表的 dtype 和搬运次数。

---

## 11. 不用 FlashAttention，还能怎么省

### 11.1 分块 attention（真正的显存方案）

把 query 按块切开，比如每块 64 个 token，每次只算 `[B, H, 64, T]` 的分数表；每块再套 `checkpoint`，反向时重算，连概率表都不存。峰值从 `O(B·H·T²)` 降到 `O(B·H·c·T)`。

代价：Python 循环、kernel 启动次数变多、反向重算。但 attention 只占 14% FLOPs，重算的代价不大。真正的问题是实现复杂，而且 `torch.compile` 对循环的融合不如单块。

什么时候值得做：当 per-block 峰值 1.42 GiB 仍然放不下时。目前 16 GB 级别的卡够用，优先级低。

### 11.2 分块 causal（只对 causal 模型）

如果 `causal=True`，现在的实现仍然把整张 `[T, T]` 都算了一遍，虽然上三角会被 mask 掉。按块只算下三角，attention FLOPs 直接减半 → 整个 block 最多快 7% 左右。

当前 `causal=False`，用不上。

### 11.3 最便宜的杠杆其实是 T

`T` 从 256 降到 64（patch 从 2 改成 4），score 表直接小 16 倍。这不是 block 代码问题，是实验配置问题；质量是否可接受要单独验证。

---

## 12. 一页建议

| 你的场景 | 建议 |
|---|---|
| naive 只作对照基线，训练开 compile | 不动代码，保持 compile |
| 要一个 eager 下也像样的参考实现 | 做第 4 节（softmax dtype）+ 第 5 节（q 预缩放） |
| 显存吃紧，且不能用 flash | 分块 attention + checkpoint；或增大 patch size |
| causal 训练 | 缓存 mask；考虑分块 causal |
| 想省更多时间 | 先确认 compile 开着；再考虑 flash（本次范围外） |

一句话总结：**eager 下改 dtype 收益很大；compile 下这些都被融合了；naive 只作基线的话，别折腾。**

---

## 13. 怎么复现这些数字

训练侧：

```bash
# eager 路径（naive attention，不 compile）
python train.py --backend naive --no-compile

# compile 路径
python train.py --backend naive
```

单 block 测量（伪代码）：

```python
block = TransformerBlock(d_model=256, n_head=8, ffn_factor=4, drop_out=0.1, ...).cuda()
x = torch.randn(256, 256, 256, device="cuda")

# warmup 若干轮
for _ in range(3):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = block(x).square().mean()
    loss.backward()
    block.zero_grad(set_to_none=True)

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
# 计时 + backward，然后读：
print(torch.cuda.max_memory_allocated() / 2**30, "GiB")
```

注意事项：

- GPU 上有别的任务时，绝对毫秒数不可比，但显存数字不受影响；
- A/B 对比最好交替跑，避免 clocks / 温度漂移；
- `torch.compile` 的第一次调用包含编译时间，要 warmup 之后再计时。

---

## 14. 附：一个与效率无关的 bug

`model.py` 的 `_init_weights` 里：

```python
elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
    nn.init.ones_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)
```

torch 2.15 的 `nn.RMSNorm` **没有 `.bias` 属性**，所以只要配置成 RMSNorm，建模型阶段就会直接抛：

```text
AttributeError: 'RMSNorm' object has no attribute 'bias'
```

修法：

```python
bias = getattr(module, "bias", None)
if bias is not None:
    nn.init.zeros_(bias)
```

---

## 15. 三句话带走

1. eager 下慢在 `[B, H, T, T]` 这张表的 dtype 往返，不是 GEMM。
2. 修法是把 softmax 的输出留在 bf16，并把 scale 提前乘到 q 上。
3. compile 下这些都被融合了；naive 只作基线的话，不用改。
