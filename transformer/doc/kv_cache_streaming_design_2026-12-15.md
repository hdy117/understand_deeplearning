---
template: doc
title: 给 TransformerBlockFlash 加 KV cache
subtitle: 为什么在 block 内加、为什么推理必须关掉 is_causal、为什么 prefill 与 decode 要分开
file: kv-cache-streaming-design
lang: zh
date: 2026-12-15
---

结论：KV cache 的接口应该在 block 层，而不只是 ImageClassifier 层。给 `TransformerBlockFlash` 加一个 `forward_inference` 和 `kv_cache` 参数，是最小改动，也不破坏 `forward` 的训练语义。

你提的方案——在 `TransformerBlockFlash` 里加 cache、加推理模式、`forward` 里判断模式——方向对。但有一个坑会直接让结果错：推理时不能继续用 `is_causal=True`。

## 1. 现在 forward 里怎么写 attention

`model/transformer_block_flash.py:196` 现在的写法：

```python title="transformer_block_flash.py" src=model/transformer_block_flash.py lines=192-204
```

只加缓存、不改这一行，结果就错。原因在下一节。

## 2. 为什么推理时 is_causal 是错的

`is_causal=True` 的意思是「左上角对齐」，掩掉 `j > i`。这个约定假设 q 与 k 从同一位置开始。

带缓存解码时 q 只有 1 个 token（位置 P），k 有 P+1 个 token（位置 0..P）。左上角对齐后，位置 0 的 query 只能看 key 0，后面的 key 全被掩掉。

实测：本仓库真实 block，`d_model=32`、`n_head=4`、`n_kv_head=2`、`T=6`，与整段 `forward()` 对比。

| 做法 | 与整段 forward 的最大误差 |
|---|---|
| 逐步解码，`is_causal=False` | 3.6e-7，浮点噪声级，等价 |
| 逐步解码，`is_causal=True` | 1.15，完全错 |
| 分块 prefill，右下角对齐 mask | 2.4e-7，等价 |

第一步（q_len=1、kv_len=1）两种做法完全一样，误差要到第二步才出现。只测第 1 个 token 会漏掉这个 bug。

```text LR
Cache empty: Prefill all tokens, is_causal=True -> Fill cache from this pass
Cache warm: Decode token by token -> is_causal=False, attend over whole cache
Chunked: Feed 2-3 tokens at once -> bottom-right aligned mask
```

## 3. 两个正确做法

路线 A：逐步解码用无掩码。新 token 的 query 天然只该看过去和现在，而 cache 里本来只有过去和现在，所以 `is_causal=False` 正确。

路线 B：分块 prefill 用右下角对齐 mask。q 长 `n_q`、k 总长 `n_k` 时，`mask = tril(ones(n_q, n_k), diagonal=n_k - n_q)`。第一块（两者相等）退化成 `is_causal=True`，后续块能看到全部历史。

路线 B 是通用的：一个分支覆盖首段 prefill、chunked prefill 和单 token decode。做法是把 `is_causal=self.causal` 换成显式 `attn_mask`。

## 4. 最小接口改动

`forward()` 保持原样。新增 `forward_inference()`，把 attention 之后那段共用逻辑抽成 `_attention_tail()`。

```python title="transformer_block_flash.py · 草图，未实现" hl=3,8,16
def forward_inference(self, x, kv_cache=None, pos=0):
    # x: [..., n_new, d_model]
    x_norm = self.norm_func_x(x)
    q, k, v = self.qkv_proj(x_norm)
    n_new = q.shape[-2]
    if kv_cache is not None:
        k = torch.cat([kv_cache["k"], k], dim=-2)
        v = torch.cat([kv_cache["v"], v], dim=-2)
    new_cache = {"k": k, "v": v} if kv_cache is not None else None
    n_kv = k.shape[-2]
    mask = torch.ones(n_new, n_kv, dtype=torch.bool,
                      device=x.device).tril(diagonal=n_kv - n_new)
    h = F.scaled_dot_product_attention(
        q.reshape(*q.shape[:-4], self.n_head, n_new, -1),
        k, v, attn_mask=mask, dropout_p=0.0,
        scale=self.scale_dot_coeff,
        enable_gqa=self.n_kv_head != self.n_head,
    )
    return self._attention_tail(x, h, n_new), new_cache
```

配套改动清单：

| 位置 | 改动 | 为什么 |
|---|---|---|
| `TransformerBlockFlash` | 新增 `forward_inference` | 不碰 `forward` 的训练路径 |
| `TransformerBlockFlash` | 抽出 `_attention_tail(x, attn_out)` | 残差、out_proj、ffn 三处与 `forward` 共用 |
| `ImageClassifier` | 新增 `generate` / `stream` | 每层一个 cache，逐层传下去 |
| `ImageClassifier` | 位置编码按 `pos` 切片 | `position_encoding[:, pos:pos+n_new]` |
| `train.py` | 不动 | 训练永远走整段 `forward` |
| `TransformerBlock`（naive） | 先不动 | 它是对照基线，不支持 cache 就显式报错 |

`forward()` 里 `self.atten_dropout` 在 `__init__` 时按 `self.training` 初始化（第 109 行），和 cache 无关，但说明「按 self 状态分支」这套写法不牢靠。`forward_inference` 里 dropout 写死 0.0。

## 5. 为什么建议新函数而不是改 forward

| 方案 | 影响面 | 风险 | 结论 |
|---|---|---|---|
| 在 `forward` 里加分支 | 训练与推理共用一条路径 | 训练行为被推理逻辑污染 | no |
| 新增 `forward_inference` + `kv_cache` 参数 | `forward` 不动 | 新路径可单独测等价性 | ok |
| cache 存 `self.kv_cache` | 多请求共享同一 module 实例 | 并发时互相串数据 | no |
| cache 作为参数传入并返回 | 调用方持有状态 | 多请求天然隔离 | ok |

推荐 `kv_cache` 参数传入、返回值传出。`nn.Module` 是共享的，`self.cache` 在 batch 或并发推理下会出错。

## 6. 三个容易忽略的细节

- `enable_gqa` 与 `is_causal` 不能同时开。实测 PyTorch 2.15 在 `q_len=1`、`enable_gqa=True`、`is_causal=True` 时能跑，但结果错。路线 A/B 都走 `attn_mask`，避开这个组合。
- cache 存 `n_kv_head` 份，不存 `n_head` 份。`n_kv_head` 在 block 的 `__init__` 里已确定，cache 形状是 `[..., n_kv_head, T, d_h_model]`。存成展开后的 `n_head` 就丢掉了 GQA 省显存的意义。
- `pos` 要显式传。位置编码在 `ImageClassifier` 里加法（`model.py:253`），流式推理时不能假设 x 从 0 开始。

## 7. 显存与收益

每层每序列 cache 大小：`2 × n_kv_head × d_h_model × T × bytes`。

| 配置 | 每序列 cache | 说明 |
|---|---|---|
| exp035：d256/h8，T=64，fp32 | 768 KiB | 本仓库图像分类，MHA |
| default：d128/h8，T=1024，fp32 | 6.0 MiB | LM 默认配置，MHA |
| GQA-2：d128/h8/n_kv_head=2，T=1024 | 1.5 MiB | 同 T，GQA 省 4 倍 |

本仓库的 CIFAR 图像分类 T=64，整段 forward 一次算完，KV cache 没有实际收益。它的用途在自回归生成：T 到 1024 时，逐 token 生成的 attention 计算量从 $O(T^2)$ 降到 $O(T)$。

## 8. 验证清单

| 测试 | 做法 | 通过标准 |
|---|---|---|
| 等价性 | 同输入，`forward()` vs 逐步 `forward_inference()` | max 误差 < 1e-5 |
| 漏步 | 故意用 `is_causal=True` 解码 | 应显著失败，证明测试有效 |
| chunked prefill | 分块 [0,2) [2,5) [5,6) | 与整段 `forward()` 等价 |
| GQA | `n_kv_head < n_head` 跑一遍 | 无报错，数值与 MHA 路径一致 |
| 无 cache | `kv_cache=None`、`pos=0`、`n_new=T` | 与 `forward()` 逐位等价 |
