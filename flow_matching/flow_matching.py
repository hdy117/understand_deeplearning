from utils import get_logger

logger = get_logger()

import math
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from config import FlowMatchingModelConfig, DEVICE, IMG_SIZE

# Parameters introduced by classifier-free guidance.  Checkpoints trained
# before CFG do not contain them, and only those may stay at their fresh
# initialization when such a checkpoint is loaded.
CFG_ONLY_PARAMETERS = {"null_label_embedding"}

# How the time/class condition reaches the transformer stack:
#   ada_ln_zero -- per-layer scale/shift/gate via AdaLN-Zero (DiT style)
#   token_inject -- condition added once to the token stream; blocks are plain
CONDITIONING_MODES = {"ada_ln_zero", "token_inject"}


def load_flow_state_dict(
    flow_net: "FlowMatching",
    state_dict: dict,
    *,
    source: str,
) -> None:
    """Load Flow weights while tolerating the CFG-only null embedding."""
    missing, unexpected = flow_net.load_state_dict(state_dict, strict=False)
    missing_cfg = [
        key for key in missing if key.split(".")[0] in CFG_ONLY_PARAMETERS
    ]
    other_missing = [key for key in missing if key not in missing_cfg]
    if other_missing or unexpected:
        raise RuntimeError(
            f"cannot load {source}: missing={other_missing}, "
            f"unexpected={unexpected}"
        )
    if missing_cfg:
        logger.info(
            f"{source} predates classifier-free guidance; "
            "null_label_embedding starts from the uniform class mixture"
        )


class Img2Tokens(nn.Module):

    def __init__(
        self,
        img_size: int = IMG_SIZE,
        kernel_size: int = 8,
    ):
        super().__init__()
        # image to tokens
        self.img_2_tokens = nn.Sequential(
            nn.Conv2d(
                in_channels=3,
                out_channels=kernel_size * kernel_size,
                kernel_size=kernel_size,
                stride=kernel_size,
                padding=0,
            )
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """image to [batch, n_token, kernel_size*kernel_size], while n_token=(img_size/kernel_size)^2

        Args:
            img (torch.Tensor): [batch, channel, h, w]

        Returns:
            torch.Tensor: [batch, n_token, kernel_size*kernel_size], while n_token=(img_size/kernel_size)^2
        """

        # check, [batch, 3, h, w]
        if img.ndim != 4:
            err = f"img dim must be 4, but got {img.ndim}."
            logger.error(err)
            raise ValueError(err)

        img_conv: torch.Tensor = self.img_2_tokens(
            img
        )  # [batch, kernel_size*kernel_size, h/8, w/8]
        img = img_conv.flatten(
            start_dim=2, end_dim=-1
        )  # [batch, kernel_size*kernel_size, n_token]
        img_tokens = img.permute(0, 2, 1)  # [batch, n_token, kernel_size*kernel_size]
        return img_tokens


class TimestepEmbedding(nn.Module):
    """Encode continuous flow-matching time into a model-width vector."""

    def __init__(self, embedding_dim: int, max_period: float = 10_000.0):
        super().__init__()
        if embedding_dim <= 0 or embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be a positive even number")

        half_dim = embedding_dim // 2
        frequencies = torch.exp(
            -math.log(max_period)
            * torch.arange(half_dim, dtype=torch.float32)
            / half_dim
        )
        # A registered buffer follows model.to(device) and is not a checkpoint parameter.
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.SiLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        angles = time[:, None] * self.frequencies[None, :]
        embedding = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.mlp(embedding)


class SinusoidalPositionEmbedding(nn.Module):
    """Standard fixed sinusoidal encoding for a sequence of token positions."""

    def __init__(
        self,
        num_positions: int,
        embedding_dim: int,
        *,
        max_period: float = 10_000.0,
    ):
        super().__init__()
        if num_positions <= 0:
            raise ValueError("num_positions must be positive")
        if embedding_dim <= 0 or embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be a positive even number")
        if max_period <= 0:
            raise ValueError("max_period must be positive")

        positions = torch.arange(num_positions, dtype=torch.float32)[:, None]
        div_term = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * (-math.log(max_period) / embedding_dim)
        )
        embedding = torch.empty(num_positions, embedding_dim)
        embedding[:, 0::2] = torch.sin(positions * div_term)
        embedding[:, 1::2] = torch.cos(positions * div_term)

        # Standard sinusoidal encodings are constants, not model weights.
        self.register_buffer("embedding", embedding[None, :, :], persistent=False)

    def forward(self) -> torch.Tensor:
        return self.embedding


class TwoDimensionalSinusoidalPositionEmbedding(nn.Module):
    """Fixed row/column sinusoidal coordinates for a square token grid."""

    def __init__(
        self,
        num_positions: int,
        embedding_dim: int,
        *,
        max_period: float = 10_000.0,
    ):
        super().__init__()
        grid_size = math.isqrt(num_positions)
        if grid_size * grid_size != num_positions:
            raise ValueError(
                "2D positional embedding requires a square token grid, got "
                f"num_positions={num_positions}"
            )
        if embedding_dim <= 0 or embedding_dim % 4 != 0:
            raise ValueError(
                "2D positional embedding requires embedding_dim divisible by 4"
            )
        if max_period <= 0:
            raise ValueError("max_period must be positive")

        axis_dim = embedding_dim // 2
        positions = torch.arange(grid_size, dtype=torch.float32)[:, None]
        div_term = torch.exp(
            torch.arange(0, axis_dim, 2, dtype=torch.float32)
            * (-math.log(max_period) / axis_dim)
        )
        axis_embedding = torch.empty(grid_size, axis_dim)
        axis_embedding[:, 0::2] = torch.sin(positions * div_term)
        axis_embedding[:, 1::2] = torch.cos(positions * div_term)

        row_embedding = axis_embedding[:, None, :].expand(
            grid_size, grid_size, axis_dim
        )
        column_embedding = axis_embedding[None, :, :].expand(
            grid_size, grid_size, axis_dim
        )
        embedding = torch.cat((row_embedding, column_embedding), dim=-1)
        self.grid_size = grid_size
        self.register_buffer(
            "embedding",
            embedding.reshape(1, num_positions, embedding_dim),
            persistent=False,
        )

    def forward(self) -> torch.Tensor:
        return self.embedding


class PlainTransformerBlock(nn.Module):
    """Transformer block with ordinary affine LayerNorm and no condition path.

    This is the control for AdaLN-Zero.  The condition (time + class) still
    exists and still drives the network -- it is added to the token stream
    once, before the stack, instead of modulating every layer.  That keeps
    classifier-free guidance fully functional while removing the per-layer
    scale/shift/gate mechanism, so the comparison isolates *how* the condition
    enters rather than *whether* it exists.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        *,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # elementwise_affine=True: this block has no external scale/shift, so
        # the norm must carry its own learned affine parameters.
        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one unconditioned attention/MLP block with a token injection.

        Args:
            hidden: Token features with shape ``[batch, n_token, d_model]``.
            condition: One global vector per batch item, shape
                ``[batch, d_model]``.  Added to every token before the norms.
        """
        if hidden.ndim != 3:
            raise ValueError(f"hidden must have rank 3, got {hidden.shape}")
        if condition.shape != (hidden.shape[0], hidden.shape[2]):
            raise ValueError(
                "condition must have shape "
                f"[{hidden.shape[0]}, {hidden.shape[2]}], got {condition.shape}"
            )

        hidden = hidden + condition[:, None, :]
        attention_output, _ = self.attn(
            self.norm1(hidden),
            self.norm1(hidden),
            self.norm1(hidden),
            need_weights=False,
        )
        hidden = hidden + attention_output
        return hidden + self.mlp(self.norm2(hidden))


class AdaLNZeroTransformerBlock(nn.Module):
    """Transformer block with per-sample scale, shift, and residual gates.

    The final modulation projection starts at zero.  Every block is therefore
    an identity residual block at initialization, then learns how strongly the
    global time-and-class condition should modulate attention and the MLP.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        *,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(
            d_model,
            elementwise_affine=False,
            eps=1e-6,
        )
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(
            d_model,
            elementwise_affine=False,
            eps=1e-6,
        )
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.ada_ln_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )

        # AdaLN-Zero: start every block as an identity operation.
        nn.init.zeros_(self.ada_ln_modulation[-1].weight)
        nn.init.zeros_(self.ada_ln_modulation[-1].bias)

    def forward(
        self,
        hidden: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one globally conditioned attention/MLP block.

        Args:
            hidden: Token features with shape ``[batch, n_token, d_model]``.
            condition: One global vector per batch item, shape
                ``[batch, d_model]``.
        """
        if hidden.ndim != 3:
            raise ValueError(f"hidden must have rank 3, got {hidden.shape}")
        if condition.shape != (hidden.shape[0], hidden.shape[2]):
            raise ValueError(
                "condition must have shape "
                f"[{hidden.shape[0]}, {hidden.shape[2]}], got {condition.shape}"
            )

        modulations = self.ada_ln_modulation(condition)[:, None, :]
        (
            shift_attention,
            scale_attention,
            gate_attention,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = modulations.chunk(6, dim=-1)

        normalized = self.norm1(hidden)
        normalized = normalized * (1.0 + scale_attention) + shift_attention
        attention_output, _ = self.attn(
            normalized,
            normalized,
            normalized,
            need_weights=False,
        )
        hidden = hidden + gate_attention * attention_output

        normalized = self.norm2(hidden)
        normalized = normalized * (1.0 + scale_mlp) + shift_mlp
        mlp_output = self.mlp(normalized)
        return hidden + gate_mlp * mlp_output


class FlowMatching(nn.Module):
    def __init__(
        self,
        model_config: FlowMatchingModelConfig | None = None,
        device=DEVICE,
    ):
        super().__init__()
        model_config = (
            model_config if model_config is not None else FlowMatchingModelConfig()
        )
        self.d_model: int = model_config.d_model  # model dim
        self.latent_channels: int = model_config.latent_channels
        self.num_tokens: int = model_config.num_tokens
        self.category_num: int = model_config.category_num
        self.n_layer: int = model_config.n_layer  # layer of model
        self.total_steps: int = (
            model_config.total_steps
        )  # total steps for flow matching
        self.n_head: int = model_config.n_head  # head for transformers
        self.conditioning: str = model_config.conditioning
        self.position_embedding_type: str = model_config.position_embedding
        self.input_adapter_type: str = model_config.input_adapter
        self.output_adapter_type: str = model_config.output_adapter
        self.gradient_checkpointing: bool = model_config.gradient_checkpointing

        logger.info(
            f"self.d_model:{self.d_model}, self.n_layer:{self.n_layer}, "
            f"self.total_steps:{self.total_steps}, self.n_head:{self.n_head}, "
            f"self.conditioning:{self.conditioning}, "
            f"self.num_tokens:{self.num_tokens}"
        )

        # check
        if (
            self.d_model <= 0
            or self.latent_channels <= 0
            or self.num_tokens <= 0
            or self.category_num <= 0
            or self.n_layer <= 0
            or self.n_head <= 0
            or self.total_steps <= 0
        ):
            raise RuntimeError(
                "d_model, latent_channels, num_tokens, category_num, n_layer, "
                "n_head, and total_steps must all be positive"
            )

        if self.d_model % self.n_head != 0:
            raise RuntimeError(
                f"d_model={self.d_model} must be divisible by n_head={self.n_head}"
            )
        if self.conditioning not in CONDITIONING_MODES:
            raise RuntimeError(
                f"conditioning must be one of {sorted(CONDITIONING_MODES)}, "
                f"got {self.conditioning!r}"
            )
        if self.position_embedding_type not in {"1d", "2d"}:
            raise RuntimeError(
                "position_embedding must be either '1d' or '2d', got "
                f"{self.position_embedding_type!r}"
            )
        if self.input_adapter_type not in {"linear", "conv2d", "conv_concat"}:
            raise RuntimeError(
                "input_adapter must be one of 'linear', 'conv2d', or "
                "'conv_concat', got "
                f"{self.input_adapter_type!r}"
            )
        if self.output_adapter_type not in {"linear", "conv2d"}:
            raise RuntimeError(
                "output_adapter must be either 'linear' or 'conv2d', got "
                f"{self.output_adapter_type!r}"
            )

        # calculate
        self.one_step: float = 1.0 / self.total_steps
        logger.info(f"self.one_step:{self.one_step}")

        # Project the VAE token width to the Transformer hidden dimension.
        # The convolutional adapter preserves the raw latent channels and
        # adds local 3x3 spatial features before flattening into tokens.
        if self.input_adapter_type == "linear":
            self.input_proj = nn.Linear(self.latent_channels, self.d_model)
            self.local_conv = None
        elif self.input_adapter_type == "conv2d":
            grid_size = math.isqrt(self.num_tokens)
            if grid_size * grid_size != self.num_tokens:
                raise RuntimeError(
                    "conv2d requires num_tokens to form a square latent grid, "
                    f"got {self.num_tokens}"
                )
            self.input_proj = None
            self.local_conv = nn.Conv2d(
                self.latent_channels,
                self.d_model,
                kernel_size=3,
                padding=1,
            )
        else:
            if self.d_model <= self.latent_channels:
                raise RuntimeError(
                    "conv_concat requires d_model > latent_channels so the "
                    "local branch has positive width"
                )
            grid_size = math.isqrt(self.num_tokens)
            if grid_size * grid_size != self.num_tokens:
                raise RuntimeError(
                    "conv_concat requires num_tokens to form a square latent "
                    f"grid, got {self.num_tokens}"
                )
            self.input_proj = None
            self.local_conv = nn.Conv2d(
                self.latent_channels,
                self.d_model - self.latent_channels,
                kernel_size=3,
                padding=1,
            )
        # Fixed coordinates make attention aware of latent-token location.
        position_embedding_cls = (
            TwoDimensionalSinusoidalPositionEmbedding
            if self.position_embedding_type == "2d"
            else SinusoidalPositionEmbedding
        )
        self.position_embed = position_embedding_cls(
            num_positions=self.num_tokens, embedding_dim=self.d_model
        )
        self.time_embed = TimestepEmbedding(self.d_model)
        self.label_embed = nn.Linear(self.category_num, self.d_model)
        # Classifier-free guidance needs a learned "no class" condition.  Its
        # initialization is the embedding of the uniform class mixture, which
        # is the natural unconditional prior: label_embed(1/K * ones).
        uniform_label = torch.full((1, self.category_num), 1.0 / self.category_num)
        self.null_label_embedding = nn.Parameter(
            self.label_embed(uniform_label).squeeze(0).detach().clone()
        )
        self.condition_mlp = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )

        # Every block receives the same global time/class embedding but learns
        # its own scale, shift, and residual gates through AdaLN-Zero.
        # token_inject replaces those blocks with plain ones and folds the
        # condition into the token stream once, before the stack.
        if self.conditioning == "ada_ln_zero":
            self.flow_matching = nn.ModuleList(
                [
                    AdaLNZeroTransformerBlock(
                        d_model=self.d_model,
                        nhead=self.n_head,
                        dim_feedforward=4 * self.d_model,
                    )
                    for _ in range(self.n_layer)
                ]
            )
        else:
            self.flow_matching = nn.ModuleList(
                [
                    PlainTransformerBlock(
                        d_model=self.d_model,
                        nhead=self.n_head,
                        dim_feedforward=4 * self.d_model,
                    )
                    for _ in range(self.n_layer)
                ]
            )

        # The public flow interface stays in VAE latent space.  The spatial
        # output adapter lets the final velocity projection mix neighboring
        # latent positions before returning to the token layout.
        if self.output_adapter_type == "linear":
            self.output_proj = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.latent_channels),
            )
        else:
            grid_size = math.isqrt(self.num_tokens)
            if grid_size * grid_size != self.num_tokens:
                raise RuntimeError(
                    "output_adapter=conv2d requires num_tokens to form a square "
                    f"latent grid, got {self.num_tokens}"
                )
            self.output_proj = nn.Conv2d(
                self.d_model,
                self.latent_channels,
                kernel_size=3,
                padding=1,
            )
        self.to(device)

    def forward(
        self,
        xt: torch.Tensor,
        T: torch.Tensor,
        label_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Predict class-conditioned latent velocity at continuous time ``T``.

        Args:
            xt (torch.Tensor): latent tokens [batch, n_token, latent_channels]
            T (torch.Tensor): continuous time [batch, 1]
            label_batch (torch.Tensor): one-hot class labels [batch, category_num]

        Returns:
            torch.Tensor: [batch, n_token, latent_channels]
        """
        # check x shape, make sure it has rank 3
        if xt.ndim != 3:
            err: str = f"x should have rank 3, but got {xt.ndim}."
            logger.error(err)
            raise ValueError(err)

        if xt.shape[-1] != self.latent_channels:
            err = (
                f"x last dimension must be {self.latent_channels}, "
                f"but got {xt.shape[-1]}."
            )
            logger.error(err)
            raise ValueError(err)

        # T must be a floating-point time column on xt's device.
        if (
            T.ndim != 2
            or T.shape != (xt.shape[0], 1)
            or T.device != xt.device
            or not T.is_floating_point()
            or not torch.all((T >= 0.0) & (T <= 1.0))
        ):
            err = (
                f"T must be floating with shape [{xt.shape[0]}, 1], "
                f"values in [0, 1], and device {xt.device}; got shape "
                f"{tuple(T.shape)}, dtype {T.dtype}, and device {T.device}."
            )
            logger.error(err)
            raise ValueError(err)
        time = T[:, 0]

        if label_batch.ndim != 2 or label_batch.shape != (
            xt.shape[0],
            self.category_num,
        ):
            err = (
                f"label_batch must be [{xt.shape[0]}, {self.category_num}], "
                f"but got {tuple(label_batch.shape)}."
            )
            logger.error(err)
            raise ValueError(err)
        if label_batch.device != xt.device:
            err = (
                f"xt and label_batch must be on the same device, "
                f"but got {xt.device} and {label_batch.device}."
            )
            logger.error(err)
            raise ValueError(err)
        if not label_batch.is_floating_point():
            err = f"label_batch must be floating point, but got {label_batch.dtype}."
            logger.error(err)
            raise ValueError(err)
        is_binary = torch.logical_or(label_batch == 0.0, label_batch == 1.0).all()
        row_sums = label_batch.sum(dim=1)
        # A row is either a one-hot class vector or the all-zero null condition
        # used by classifier-free guidance.
        is_valid_row = torch.logical_or(
            torch.eq(row_sums, 1.0),
            torch.eq(row_sums, 0.0),
        ).all()
        if not is_binary or not is_valid_row:
            err = (
                "label_batch rows must each be one-hot or the all-zero null "
                "condition."
            )
            logger.error(err)
            raise ValueError(err)

        expected_tokens = self.position_embed.embedding.shape[1]
        if xt.shape[1] != expected_tokens:
            err = (
                f"xt must contain {expected_tokens} latent tokens, "
                f"but got {xt.shape[1]}."
            )
            logger.error(err)
            raise ValueError(err)

        if self.input_adapter_type == "linear":
            hidden = self.input_proj(xt)
        elif self.input_adapter_type == "conv2d":
            grid_size = math.isqrt(self.num_tokens)
            spatial = xt.transpose(1, 2).reshape(
                xt.shape[0],
                self.latent_channels,
                grid_size,
                grid_size,
            )
            hidden = self.local_conv(spatial)
            hidden = hidden.flatten(start_dim=2).transpose(1, 2)
        else:
            grid_size = math.isqrt(self.num_tokens)
            spatial = xt.transpose(1, 2).reshape(
                xt.shape[0],
                self.latent_channels,
                grid_size,
                grid_size,
            )
            local_features = self.local_conv(spatial)
            hidden = torch.cat((spatial, local_features), dim=1)
            hidden = hidden.flatten(start_dim=2).transpose(1, 2)
        hidden = hidden + self.position_embed()
        # Rows that are all zeros select the learned null condition.  Keeping
        # this inside forward() means the null path trains with the same
        # network, which is exactly what classifier-free guidance needs.
        label_embedding = self.label_embed(label_batch)
        null_mask = label_batch.sum(dim=-1) == 0.0
        label_embedding = torch.where(
            null_mask[:, None],
            self.null_label_embedding[None, :],
            label_embedding,
        )
        condition = self.condition_mlp(
            torch.cat(
                (self.time_embed(time), label_embedding),
                dim=-1,
            )
        )
        if self.conditioning == "token_inject":
            # Re-inject the global condition at every layer, broadcast over
            # the token axis.  Re-injecting (rather than adding it once before
            # the stack) keeps the signal from being washed out over 12 layers
            # of attention and MLP, which would conflate "no AdaLN" with
            # "condition diluted by depth".
            for block in self.flow_matching:
                if self.gradient_checkpointing and self.training:
                    hidden = checkpoint(
                        block,
                        hidden,
                        condition,
                        use_reentrant=False,
                    )
                else:
                    hidden = block(hidden, condition)
        else:
            for block in self.flow_matching:
                if self.gradient_checkpointing and self.training:
                    hidden = checkpoint(
                        block,
                        hidden,
                        condition,
                        use_reentrant=False,
                    )
                else:
                    hidden = block(hidden, condition)
        if self.output_adapter_type == "linear":
            pred_velocity = self.output_proj(hidden)
        else:
            grid_size = math.isqrt(self.num_tokens)
            hidden_spatial = hidden.transpose(1, 2).reshape(
                xt.shape[0],
                self.d_model,
                grid_size,
                grid_size,
            )
            pred_velocity = self.output_proj(hidden_spatial)
            pred_velocity = pred_velocity.flatten(start_dim=2).transpose(1, 2)

        return pred_velocity

    def forward_with_guidance(
        self,
        xt: torch.Tensor,
        T: torch.Tensor,
        label_batch: torch.Tensor,
        guidance_scale: float,
    ) -> torch.Tensor:
        """Return a classifier-free guided velocity field.

        The guided field extrapolates away from the unconditional prediction:

        $$v_{cfg} = v_{uncond} + w (v_{cond} - v_{uncond})$$

        ``guidance_scale == 1.0`` is exactly the ordinary conditional field and
        ``guidance_scale == 0.0`` the unconditional one.  Values above one
        sharpen the class-conditional structure at the cost of diversity.

        Args:
            xt: latent tokens [batch, n_token, latent_channels]
            T: continuous time [batch, 1]
            label_batch: one-hot class labels [batch, category_num]
            guidance_scale: guidance weight w

        Returns:
            torch.Tensor: guided velocity [batch, n_token, latent_channels]
        """
        if guidance_scale < 0.0:
            raise ValueError(
                f"guidance_scale must be non-negative, got {guidance_scale}"
            )
        if guidance_scale == 1.0:
            return self.forward(xt, T, label_batch)

        # Batch the conditional and null passes into one forward so attention
        # kernels process a single larger tensor instead of two small ones.
        null_labels = torch.zeros_like(label_batch)
        velocity = self.forward(
            torch.cat((xt, xt), dim=0),
            torch.cat((T, T), dim=0),
            torch.cat((label_batch, null_labels), dim=0),
        )
        cond_velocity, null_velocity = velocity.chunk(2, dim=0)
        return null_velocity + guidance_scale * (cond_velocity - null_velocity)

    def get_xt_and_xt_dot(
        self, x0: torch.Tensor, x1: torch.Tensor, T: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """scheduler for flow matching, return x_t and target velocity

        Args:
            x0 (torch.Tensor): noise
            x1 (torch.Tensor): target
            T (torch.Tensor): continuous time [batch] in [0, 1]

        Returns:
            tuple[torch.Tensor, torch.Tensor]: x_t, x_t_dot
        """
        if x0.shape != x1.shape:
            raise ValueError(
                f"x0 and x1 must have the same shape, got {x0.shape} and {x1.shape}"
            )
        t = T.reshape(-1, *([1] * (x0.ndim - 1)))
        x_t = (1.0 - t) * x0 + t * x1  # calcualte x_t by t and x0, x1
        x_t_dot = x1 - x0  # calculate x_t dot

        return (x_t, x_t_dot)


if __name__ == "__main__":
    model_cfg = FlowMatchingModelConfig()
    device = DEVICE
    flow_matching_net = FlowMatching(model_config=model_cfg, device=device)
    x1 = torch.randn(
        size=[64, model_cfg.num_tokens, model_cfg.latent_channels],
        device=device,
    )
    x0 = torch.randn_like(x1, device=x1.device)
    class_ids = torch.arange(x1.shape[0], device=device) % model_cfg.category_num
    label_batch = torch.eye(model_cfg.category_num, device=device)[class_ids]

    # get x_t
    for i in range(model_cfg.total_steps):
        time = torch.full(
            (x1.shape[0], 1),
            i / model_cfg.total_steps,
            device=device,
        )
        xt, xt_dot = flow_matching_net.get_xt_and_xt_dot(
            x0=x0,
            x1=x1,
            T=time,
        )
        pred_velocity = flow_matching_net.forward(xt, time, label_batch)
        logger.info(f"xt.shape:{xt.shape}, xt_dot.shape:{xt_dot.shape}")
