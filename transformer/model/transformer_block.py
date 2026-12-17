import torch.nn as nn
from cfg import model_config_pb2 as config_pb2
import torch
import torch.nn.functional as F
import math

from utils import get_logger, check_model_cfg

logger = get_logger()


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        ffn_factor: int,
        drop_out: float,
        causal: bool = False,
        activation_func_type: config_pb2.ActivationFuncType = config_pb2.ActivationFuncType.ACTIVATION_GELU,
        norm_func_type: config_pb2.NormType = config_pb2.NormType.NORM_TYPE_LAYERNORM,
        norm_eps: float = 1e-6,
        attention_type: config_pb2.AttentionType = config_pb2.AttentionType.ATTENTION_TYPE_MHA,
        n_kv_head: int = 0,
    ):
        super().__init__()
        self.d_model: int = d_model  # d model of transformer block
        self.n_head: int = n_head  # multi-head attention
        self.d_h_model: int = self.d_model // self.n_head  # d_h_model for each head
        self.d_model_ffn: int = ffn_factor * self.d_model  # d_model of ffn layer

        # activation func, like relu, gelu, silu
        self.activation_func_type: config_pb2.ActivationFuncType = activation_func_type

        # norm type, like layer norm ,rmsnorm
        self.norm_func_type: config_pb2.NormType = norm_func_type

        # eps for norm
        self.norm_eps = norm_eps

        self.causal: bool = causal  # using causal attention or not

        self.drop_out = drop_out  # attention dropout

        # attention type, like MHA, GQA
        self.attention_type: config_pb2.AttentionType = attention_type
        # number of kv head used in this attention
        self.n_kv_head: int = n_kv_head

        # set n_kv_head to n_head if using MHA
        if self.attention_type == config_pb2.AttentionType.ATTENTION_TYPE_MHA:
            self.n_kv_head = self.n_head

        # check self.n_kv_head
        if self.n_kv_head < 1:
            logger.error(
                f"value of n_kv_head should be at least 1, current is {self.n_kv_head}"
            )
            raise ValueError(
                f"value of n_kv_head should be at least 1, current is {self.n_kv_head}"
            )

        # q in each group
        self.n_q_per_group: int = self.n_head // self.n_kv_head

        # check
        if self.n_head % self.n_kv_head != 0:
            logger.error(
                f"n_head should be divisible by n_kv_head, current is {self.n_head}, {self.n_kv_head}"
            )
            raise ValueError(
                f"n_head should be divisible by n_kv_head, current is {self.n_head}, {self.n_kv_head}"
            )

        # scale dot coeff
        self.scale_dot_coeff: float = 1.0 / math.sqrt(self.d_h_model)

        logger.info(f"attention type is {self.attention_type}")
        logger.info(f"head for kv is {self.n_kv_head}")
        logger.info(f"self.causal is {self.causal}")
        logger.info(f"drop_out is {self.drop_out}")
        logger.info(f"norm_eps is {self.norm_eps}")
        logger.info(f"self.scale_dot_coeff:{self.scale_dot_coeff}")

        # qkv projection
        self.q_proj = nn.Linear(in_features=self.d_model, out_features=self.d_model)
        self.k_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_h_model * self.n_kv_head
        )
        self.v_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_h_model * self.n_kv_head
        )

        # output projection: 把各 head 拼回后做一次线性混合，再送进 residual
        self.attention_out_proj = nn.Linear(
            in_features=self.d_model, out_features=self.d_model
        )

        # activation function
        self.activation_func = self.create_activation_func(self.activation_func_type)

        # norm function
        self.norm_func_x: nn.LayerNorm | nn.RMSNorm = self.create_norm_func(
            self.norm_func_type, self.norm_eps
        )
        self.norm_func_h: nn.LayerNorm | nn.RMSNorm = self.create_norm_func(
            self.norm_func_type, self.norm_eps
        )

        # drop out works only when training
        self.atten_dropout = nn.Dropout(p=self.drop_out if self.training else 0.0)

        # ffn
        self.ffn = nn.Sequential(
            nn.Linear(
                in_features=self.d_model,
                out_features=self.d_model_ffn,
            ),
            self.activation_func,
            nn.Linear(
                in_features=self.d_model_ffn,
                out_features=self.d_model,
            ),
        )

    def qkv_proj(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """ """
        # x expected shape: [..., n_token, d_model]
        x_shape = x.shape
        lead_dim: int = x_shape[:-2]
        n_token: int = x_shape[-2]
        d_model: int = x_shape[-1]

        # check d model
        if d_model != self.d_model:
            raise ValueError(
                f"qkv projection input dim {d_model} does not match "
                f"model config self.d_model {self.d_model}"
            )

        # qkv proj
        q: torch.Tensor = self.q_proj(x)
        k: torch.Tensor = self.k_proj(x)
        v: torch.Tensor = self.v_proj(x)

        # view [..., n_token, d-model] -> [...,n_token, n_head, d_model] -> [..., n_head, n_token, d_model]
        q = q.view(*lead_dim, n_token, self.n_head, self.d_h_model).transpose(-3, -2)
        k = k.view(*lead_dim, n_token, self.n_kv_head, self.d_h_model).transpose(-3, -2)
        v = v.view(*lead_dim, n_token, self.n_kv_head, self.d_h_model).transpose(-3, -2)

        # unsequeeze
        q = q.reshape(
            *lead_dim, self.n_kv_head, self.n_q_per_group, n_token, self.d_h_model
        )
        k = k.reshape(*lead_dim, self.n_kv_head, 1, n_token, self.d_h_model)
        v = v.reshape(*lead_dim, self.n_kv_head, 1, n_token, self.d_h_model)

        return q, k, v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """ """
        # x expected shape: [..., n_token, d_model]
        x_shape = x.shape
        lead_dim: int = x_shape[:-2]
        n_token: int = x_shape[-2]
        d_model: int = x_shape[-1]

        # check d model
        if d_model != self.d_model:
            raise ValueError(
                f"qkv projection input dim {d_model} does not match "
                f"model config self.d_model {self.d_model}"
            )

        # norm
        x_norm = self.norm_func_x(x)

        # qkv projection
        # q:[..., n_kv_head, n_kv_pergroup, n_token, d_h_model]
        # k:[..., n_kv_head, 1, n_token, d_h_model]
        # v:[..., n_kv_head, 1, n_token, d_h_model]
        q, k, v = self.qkv_proj(x_norm)

        # attention score
        attention_score = torch.matmul(q, k.transpose(-2, -1)) * self.scale_dot_coeff

        # if causal attention, mask the future
        if self.causal:
            causal_mask = torch.triu(
                torch.ones(size=[n_token, n_token], device=x.device), diagonal=1
            ).bool()
            attention_score.masked_fill_(causal_mask, float("-inf"))

        # softmax of attention score
        attention_score_scaled = F.softmax(attention_score, dim=-1)

        # attention dropout
        attention_score_scaled: torch.Tensor = self.atten_dropout(
            attention_score_scaled
        )

        # output, [..., n_kv_head, n_q_per_group, n_token, d_h_model]
        h: torch.Tensor = torch.matmul(attention_score_scaled, v)
        # output, [..., n_head, n_token, d_h_model]
        h = h.view(*lead_dim, self.n_head, n_token, self.d_h_model)
        # output, [..., n_token, n_head, d_h_model]
        h = h.transpose(-3, -2)
        h = h.reshape(*lead_dim, n_token, self.d_model)
        # concat heads: [..., n_token, d_model]，再过 out_proj 做跨 head 混合
        h: torch.Tensor = self.attention_out_proj(h)
        # output [..., n_token, d_model] with residual
        h = x + h

        # ffn with residual
        h_norm = self.norm_func_h(h)
        out: torch.Tensor = h + self.ffn.forward(h_norm)

        return out

    def create_activation_func(
        self, activation_func_type: config_pb2.ActivationFuncType
    ) -> nn.ReLU | nn.GELU | nn.SiLU:
        if activation_func_type == config_pb2.ActivationFuncType.ACTIVATION_RELU:
            return nn.ReLU()
        elif activation_func_type == config_pb2.ActivationFuncType.ACTIVATION_GELU:
            return nn.GELU()
        elif activation_func_type == config_pb2.ActivationFuncType.ACTIVATION_SILU:
            return nn.SiLU()
        else:
            raise ValueError(f"invalid activation_func_type: {activation_func_type}")

    def create_norm_func(
        self, norm_func_type: config_pb2.NormType, norm_eps: float = 1e-6
    ) -> nn.LayerNorm | nn.RMSNorm:
        if norm_func_type == config_pb2.NormType.NORM_TYPE_LAYERNORM:
            return nn.LayerNorm(self.d_model, eps=norm_eps)
        elif norm_func_type == config_pb2.NormType.NORM_TYPE_RMSNORM:
            return nn.RMSNorm(self.d_model, eps=norm_eps)
        else:
            raise ValueError(f"invalid norm_func_type: {norm_func_type}")
