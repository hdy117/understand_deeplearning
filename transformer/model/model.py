"""CIFAR-10 分类 Transformer。

结构：
    image [B, 3, H, W]
      -> ConvPatchStem      Conv2d(k=2, s=2) -> [B, 256, d_model]
      -> + sinusoidal       [B, 256, d_model]     固定位置编码，无参数
      -> N x TransformerBlock(Flash)
      -> mean pool          [B, d_model]
      -> LayerNorm + Linear -> [B, n_class]

可选项：
- ``attention_backend``：``"sdpa"``（默认，fused scaled_dot_product_attention）
  或 ``"naive"``（显式 [B,H,T,T] 矩阵，用来对照）。
- ``gradient_checkpointing``：用重算换显存，激活峰值从 ~8GB 降到 ~2GB，
  代价是训练慢 20-30%。来自 ``model_config.gradient_checkpointing``。

``TransformerBlock`` 来自 ``model/transformer_block.py`` 或
``model/transformer_block_flash.py``，本文件不修改它们。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from cfg import model_config_pb2 as config_pb2
from model.transformer_block import TransformerBlock
from model.transformer_block_flash import TransformerBlockFlash
from utils import get_logger, check_model_cfg

logger = get_logger()

_BLOCK_TYPES = {
    "sdpa": TransformerBlockFlash,
    "naive": TransformerBlock,
}


def sinusoidal_encoding(n_token: int, d_model: int) -> torch.Tensor:
    """标准 sinusoidal 位置编码，返回 [1, n_token, d_model]。

    偶数维用 sin，奇数维用 cos，频率按
    ``1 / 10000^(2i/d_model)`` 等比衰减。
    """
    position = torch.arange(n_token, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(n_token, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
    return pe.unsqueeze(0)


class ConvPatchStem(nn.Module):
    """用 Conv2d 完成 patch 切分 + 投影。

    Conv2d(in=3, out=d_model, kernel=p, stride=p) 的非重叠卷积。
    [B, 3, H, W] -> [B, d_model, H/p, W/p] -> flatten(N) -> [B, N, d_model]
    """

    def __init__(self, in_channels: int, d_model: int, patch_size: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            d_model,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # [B, 3, H, W] -> [B, d_model, g, g] -> [B, g*g, d_model]
        return self.proj(image).flatten(2).transpose(1, 2)


class ImageClassifier(nn.Module):
    """ViT 风格分类器：卷积 stem 自己做 patchify，外部只需给图像尺寸。

    token 数由 ``(image_size // patch_size) ** 2`` 在内部推导，
    不需要调用方传入，避免数据集和模型各算一遍导致不一致。
    """

    def __init__(
        self,
        model_config: config_pb2.ModelConfig,
        n_class: int,
        patch_size: int = 2,
        image_size: int = 32,
        in_channels: int = 3,
        attention_backend: str = "sdpa",
        gradient_checkpointing: bool | None = None,
    ) -> None:
        super().__init__()
        if attention_backend not in _BLOCK_TYPES:
            raise ValueError(
                f"attention_backend must be one of {sorted(_BLOCK_TYPES)}, "
                f"got {attention_backend!r}"
            )

        self.model_config = model_config
        self.n_class = n_class
        self.patch_size = patch_size
        self.image_size = image_size
        self.attention_backend = attention_backend

        # 显式参数优先，否则读 model_config；两边都没设则关闭
        if gradient_checkpointing is None:
            gradient_checkpointing = bool(model_config.gradient_checkpointing)
        self.gradient_checkpointing = gradient_checkpointing
        self._grad_ckpt_active = False

        d_model = model_config.d_model
        grid = image_size // patch_size
        self.grid = grid
        self.n_token = grid * grid

        # --- patch embedding：全部在模型内部完成 ---
        self.patch_stem = ConvPatchStem(in_channels, d_model, patch_size)

        # --- 位置编码 ---
        if (
            model_config.positional_encoding
            == config_pb2.POSITIONAL_ENCODING_SINUSOIDAL
        ):
            pe = sinusoidal_encoding(self.n_token, d_model)
            self.register_buffer("position_encoding", pe, persistent=False)
        elif model_config.positional_encoding == config_pb2.POSITIONAL_ENCODING_NONE:
            self.position_encoding = None
        else:
            raise NotImplementedError(
                "ImageClassifier only implements SINUSOIDAL / NONE; got "
                f"{config_pb2.PositionalEncoding.Name(model_config.positional_encoding)}"
            )

        # --- Transformer blocks ---
        block_cls = _BLOCK_TYPES[attention_backend]
        self.blocks = nn.ModuleList(
            [
                block_cls(
                    d_model=d_model,
                    n_head=model_config.n_head,
                    ffn_factor=model_config.d_ffn_factor or 4,
                    drop_out=model_config.attention_dropout,
                    causal=model_config.causal,
                    activation_func_type=model_config.activation,
                    norm_func_type=model_config.norm_type,
                    norm_eps=model_config.norm_eps or 1e-5,
                    attention_type=model_config.attention_type,
                    n_kv_head=model_config.n_kv_head,
                )
                for _ in range(model_config.n_layer)
            ]
        )

        # --- 输出头 ---
        self.head_norm = nn.LayerNorm(d_model, eps=model_config.norm_eps or 1e-5)
        self.head = nn.Linear(d_model, n_class)

        self._init_weights(model_config.init_std or 0.02)

    # ------------------------------------------------------------------
    def _init_weights(self, std: float) -> None:
        """GPT-2 风格初始化：Linear/Conv 权重 N(0, std)；LayerNorm 权重置 1。"""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
                nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    def train(self, mode: bool = True) -> "ImageClassifier":
        """gradient checkpointing 只在训练时生效（eval 下重算没有收益）。"""
        self._grad_ckpt_active = bool(mode and self.gradient_checkpointing)
        return super().train(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3, H, W]
        x = self.patch_stem(x)  # [B, N, d_model]

        if self.position_encoding is not None:
            x = x + self.position_encoding[:, : x.size(1)]

        for block in self.blocks:
            if self._grad_ckpt_active:
                # use_reentrant=False 支持非张量输入输出、兼容 autocast
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        x = x.mean(dim=1)  # [B, d_model]
        x = self.head_norm(x)
        return self.head(x)  # [B, n_class]


def build_classifier(
    model_config: config_pb2.ModelConfig,
    n_class: int,
    device: str | torch.device = "cuda",
    *,
    patch_size: int = 2,
    image_size: int = 32,
    attention_backend: str = "sdpa",
    gradient_checkpointing: bool | None = None,
) -> ImageClassifier:
    """构造并按配置校验后搬到 device。"""
    errors = check_model_cfg(model_config)
    if errors:
        raise ValueError("invalid ModelConfig:\n  - " + "\n  - ".join(errors))
    return ImageClassifier(
        model_config,
        n_class=n_class,
        patch_size=patch_size,
        image_size=image_size,
        attention_backend=attention_backend,
        gradient_checkpointing=gradient_checkpointing,
    ).to(device)


if __name__ == "__main__":
    from cfg.config_serializer import make_default

    cfg = make_default()
    cfg.d_model = 256
    cfg.n_head = 8
    cfg.n_layer = 8
    cfg.activation = config_pb2.ACTIVATION_RELU
    cfg.attention_dropout = 0.1
    cfg.causal = False

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for backend in ("sdpa", "naive"):
        for ckpt in (False, True):
            m = build_classifier(
                cfg,
                n_class=10,
                device=dev,
                attention_backend=backend,
                gradient_checkpointing=ckpt,
            ).train()
            logits = m(torch.randn(8, 3, 32, 32, device=dev))
            n_param = sum(p.numel() for p in m.parameters())
            logger.info(
                "backend={} ckpt={} params={:,} tokens={} logits={}",
                backend,
                ckpt,
                n_param,
                m.n_token,
                tuple(logits.shape),
            )
