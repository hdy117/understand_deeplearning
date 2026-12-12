"""CIFAR-10 分类 Transformer。

两种 patch embedding 方式：

**方案一（Linear patchify）** ：数据集侧展平 patch，模型用 Linear 投影
    image [B,3,32,32] -> 数据集 -> [B, N, p*p*3] -> Linear -> [B,N,d_model]

**方案二（Conv2d stem，推荐）** ：patch 切分与投影由卷积一次完成
    Conv2d(3, d_model, kernel_size=p, stride=p)
    image [B,3,32,32] -> conv -> [B, d_model, 16, 16] -> flatten -> [B, 256, d_model]

方案二的优点：
- Conv2d 在 GPU 上融合了一次性完成切分 + 投影，比 Linear 的 reshape 路径快
- token 数 16x16=256，是方案一（8x8=64）的 4 倍，每个 token 看到的区域更细
- 用 stride=p 的非重叠卷积，等价于 ViT 的 patch embedding，但权重共享在 kernel 上

之外都是标准的 ViT 结构：sinusoidal 位置编码 + N x TransformerBlock + mean pool。
位置编码方案由 ``model_config.positional_encoding`` 决定（SINUSOIDAL 为默认）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from cfg import model_config_pb2 as config_pb2
from model.transformer_block import TransformerBlock
from utils import get_logger, check_model_cfg

logger = get_logger()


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
        x = self.proj(image)
        x = x.flatten(2).transpose(1, 2)
        return x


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
        stem: str = "conv",
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.n_class = n_class
        self.patch_size = patch_size
        self.image_size = image_size
        self.stem_type = stem

        d_model = model_config.d_model

        # --- patch embedding ---
        if stem == "conv":
            # Conv2d 完成 patch 切分 + 投影；token 数由卷积输出尺寸决定
            self.patch_stem = ConvPatchStem(in_channels, d_model, patch_size)
            grid = image_size // patch_size
            n_token = grid * grid
        elif stem == "linear":
            # 备选：Linear 投影（需要数据集侧展平 patch）
            patch_dim = patch_size * patch_size * in_channels
            self.input_proj = nn.Linear(patch_dim, d_model)
            self.patch_stem = None
            grid = image_size // patch_size
            n_token = grid * grid
        else:
            raise ValueError(f"unknown stem type: {stem}")

        self.n_token = n_token
        self.grid = grid

        # --- 位置编码 ---
        if (
            model_config.positional_encoding
            == config_pb2.POSITIONAL_ENCODING_SINUSOIDAL
        ):
            pe = sinusoidal_encoding(n_token, d_model)
            self.register_buffer("position_encoding", pe, persistent=False)
        elif (
            model_config.positional_encoding
            == config_pb2.POSITIONAL_ENCODING_NONE
        ):
            self.position_encoding = None
        else:
            raise NotImplementedError(
                "ImageClassifier only implements SINUSOIDAL / NONE; got "
                f"{config_pb2.PositionalEncoding.Name(model_config.positional_encoding)}"
            )

        # --- Transformer blocks ---
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 方案二：x = [B, 3, H, W]
        # 方案一：x = [B, N, patch_dim]
        if self.stem_type == "conv":
            x = self.patch_stem(x)          # [B, N, d_model]
        else:
            x = self.input_proj(x)

        if self.position_encoding is not None:
            x = x + self.position_encoding[:, : x.size(1)]

        for block in self.blocks:
            x = block(x)

        x = x.mean(dim=1)                   # [B, d_model]
        x = self.head_norm(x)
        return self.head(x)                 # [B, n_class]


def build_classifier(
    model_config: config_pb2.ModelConfig,
    n_class: int,
    device: str | torch.device = "cuda",
    *,
    patch_size: int = 2,
    image_size: int = 32,
    stem: str = "conv",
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
        stem=stem,
    ).to(device)


if __name__ == "__main__":
    from cfg.config_serializer import make_default

    cfg = make_default()
    cfg.d_model = 256
    cfg.n_head = 8
    cfg.n_layer = 6
    cfg.positional_encoding = config_pb2.POSITIONAL_ENCODING_SINUSOIDAL
    cfg.norm_type = config_pb2.NORM_TYPE_LAYERNORM
    cfg.activation = config_pb2.ACTIVATION_RELU
    cfg.attention_type = config_pb2.ATTENTION_TYPE_MHA
    cfg.causal = False
    cfg.attention_dropout = 0.1

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_classifier(cfg, n_class=10, device=dev, patch_size=2, stem="conv")
    n_param = sum(p.numel() for p in model.parameters())
    logger.info("model params: {:,}", n_param)
    logger.info("tokens: {}", model.n_token)

    img = torch.randn(8, 3, 32, 32, device=dev)
    logits = model(img)
    logger.info("logits shape: {}", tuple(logits.shape))
