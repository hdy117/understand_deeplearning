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

    默认模式（``cct=False``）：
        Conv2d(in=3, out=d_model, kernel=p, stride=p) 的非重叠卷积。
        [B, 3, H, W] -> [B, d_model, H/p, W/p] -> flatten(N) -> [B, N, d_model]

    CCT 风格模式（``cct=True``，参考 CCT-7/3x1 的 tokenizer）：
        Conv2d(in=3, out=d_model, kernel=3, stride=1, padding=1)
        → BatchNorm2d → ReLU
        → MaxPool2d(kernel=3, stride=2, padding=1)
        [B, 3, 32, 32] -> [B, d_model, 16, 16] -> flatten(N) -> [B, 256, d_model]
        总 stride 固定为 2；token 数 = (image_size // 2) ** 2。

    ``use_batchnorm=True`` 时在卷积后、flatten 前接 BatchNorm2d（默认模式）；
    CCT 模式始终带 BN（CCT 本身没有，这里按实验要求保留）。
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        patch_size: int,
        use_batchnorm: bool = False,
        cct: bool = False,
    ) -> None:
        super().__init__()
        self.cct = cct
        if cct:
            self.conv = nn.Conv2d(
                in_channels,
                d_model,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True,
            )
            self.norm = nn.BatchNorm2d(d_model)
            self.act = nn.ReLU()
            self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            return

        self.proj = nn.Conv2d(
            in_channels,
            d_model,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )
        self.norm = nn.BatchNorm2d(d_model) if use_batchnorm else None

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # [B, 3, H, W] -> [B, d_model, g, g] -> [B, g*g, d_model]
        if self.cct:
            x = self.conv(image)
            x = self.norm(x)
            x = self.act(x)
            x = self.pool(x)
            return x.flatten(2).transpose(1, 2)

        x = self.proj(image)
        if self.norm is not None:
            x = self.norm(x)
        return x.flatten(2).transpose(1, 2)

    @staticmethod
    def token_count(image_size: int, patch_size: int, cct: bool) -> int:
        """token 数：CCT 模式为 (image_size//2)^2，否则为 (image_size//patch_size)^2。"""
        if cct:
            # conv(k3,s1,p1) 保持尺寸，maxpool(k3,s2,p1) 减半
            side = (image_size + 2 * 1 - 3) // 1 + 1
            side = (side + 2 * 1 - 3) // 2 + 1
            return side * side
        grid = image_size // patch_size
        return grid * grid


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
        self.stem_cct = bool(model_config.stem_cct)
        self.n_token = ConvPatchStem.token_count(
            image_size, patch_size, self.stem_cct
        )
        self.grid = int(round(self.n_token ** 0.5))

        # --- patch embedding：全部在模型内部完成 ---
        self.patch_stem = ConvPatchStem(
            in_channels,
            d_model,
            patch_size,
            use_batchnorm=bool(model_config.stem_batchnorm),
            cct=self.stem_cct,
        )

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
        # 池化：默认 mean pool；use_seq_pool 时用 CCT 的 SeqPool（可学习加权）
        self.use_seq_pool = bool(model_config.use_seq_pool)
        if self.use_seq_pool:
            self.seq_pool = nn.Linear(d_model, 1)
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

        x = x.mean(dim=1) if not self.use_seq_pool else self._seq_pool(x)
        x = self.head_norm(x)
        return self.head(x)  # [B, n_class]

    def _seq_pool(self, x: torch.Tensor) -> torch.Tensor:
        """CCT 的 SeqPool：每个 token 打一个分数，softmax 后加权求和。

        ``x``: [B, N, d] -> [B, d]
        """
        weights = torch.softmax(self.seq_pool(x), dim=1)  # [B, N, 1]
        return (weights * x).sum(dim=1)


def build_classifier(
    model_config: config_pb2.ModelConfig,
    n_class: int,
    device: str | torch.device = "cuda",
    *,
    attention_backend: str = "sdpa",
    gradient_checkpointing: bool | None = None,
) -> ImageClassifier:
    """构造并按配置校验后搬到 device。

    patch_size / image_size 也来自 ModelConfig（0 表示默认 2 / 32），
    这样所有实验差异都能写进 cfg/*.json，不在代码里硬编码。
    """
    errors = check_model_cfg(model_config)
    if errors:
        raise ValueError("invalid ModelConfig:\n  - " + "\n  - ".join(errors))
    patch_size = model_config.patch_size or 2
    image_size = model_config.image_size or 32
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
