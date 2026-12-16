"""全局日志：基于 loguru，一次配置，控制台 + 文件双写。

用法
----
>>> from utils import setup_logger, logger
>>> setup_logger(level="DEBUG")
>>> logger.info("训练开始")

或者只拿 logger（首次调用自动用默认配置）：
>>> from utils import get_logger
>>> logger = get_logger()
>>> logger.info("hello")

默认日志写到 ``transformer/logs/transformer_<时间戳>.log``，每次运行新建
一个文件；``LOG_FILE`` 保存实际路径，方便训练结束后回看。
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, TextIO

import loguru
from loguru import logger

try:  # 生成物不入库：先运行 generate_proto.sh
    from cfg import model_config_pb2 as config_pb2
except ImportError:  # 纯日志功能不依赖 proto
    config_pb2 = None  # type: ignore[assignment]

__all__ = [
    "logger",
    "setup_logger",
    "get_logger",
    "log_time",
    "check_model_cfg",
    "LOG_FILE",
    "DEFAULT_LOG_DIR",
]

#: 默认日志目录（相对本文件，避免受 CWD 影响）
DEFAULT_LOG_DIR: Path = Path(__file__).resolve().parent / "logs"

#: 控制台格式：时间 | 级别 | 模块:函数:行号 | 内容
_CONSOLE_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)
#: 文件格式：纯文本，方便 grep
_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
    "{name}:{function}:{line} | {message}"
)

#: 当前日志文件路径（未启用文件 sink 时为 None）
LOG_FILE: Path | None = None

_configured = False


def setup_logger(
    log_dir: str | Path | None = DEFAULT_LOG_DIR,
    level: str | int = "INFO",
    *,
    name: str = "transformer",
    filename: str | None = None,
    console: bool = True,
    stream: TextIO = sys.stderr,
    rotation: str | int = "10 MB",
    retention: str | int = "10 days",
    compression: str | None = "zip",
    enqueue: bool = True,
    colorize: bool | None = None,
) -> loguru.Logger:
    """装配日志 sink（输出目的地）：控制台一个、文件一个。

    loguru 自带一个 stderr sink，先 ``remove()`` 再重装，因此重复调用不会
    出现日志翻倍，最后一次调用生效（幂等 + force）。

    参数
    ----
    log_dir:     日志目录；``None`` 表示只输出到控制台。
    level:       最低级别，``"DEBUG"`` / ``"INFO"`` / ``"WARNING"`` ...
    name:        日志文件前缀，默认 ``"transformer"``。
    filename:    完整文件名；缺省 ``<name>_<时间戳>.log``，每次运行新建。
    rotation:    单个文件的条件，``"10 MB"`` / ``"1 day"`` / ``"00:00"``。
    retention:   旧文件保留策略，``"10 days"`` / ``"1 month"`` / ``5``。
    compression: 旧文件压缩格式，``"zip"`` / ``"gz"`` / ``None``。
    enqueue:     多进程/多线程安全写文件（DataLoader worker 常用）。
    colorize:    ``None`` 自动判断是否 TTY。

    返回
    ----
    loguru 的全局 ``logger``，可直接 ``logger.info(...)``。
    """
    global LOG_FILE, _configured

    logger.remove()  # 去掉默认 sink，避免重复输出

    if console:
        logger.add(
            stream,
            level=level,
            format=_CONSOLE_FORMAT,
            colorize=colorize,
            backtrace=True,
            diagnose=True,
        )

    LOG_FILE = None
    if log_dir is not None:
        path = Path(log_dir)
        path.mkdir(parents=True, exist_ok=True)
        if filename is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            filename = f"{name}_{stamp}.log"
        LOG_FILE = path / filename
        logger.add(
            str(LOG_FILE),
            level=level,
            format=_FILE_FORMAT,
            rotation=rotation,
            retention=retention,
            compression=compression,
            encoding="utf-8",
            enqueue=enqueue,
            backtrace=True,
            diagnose=True,
        )

    _configured = True
    return logger


def get_logger() -> loguru.Logger:
    """取全局 logger；若尚未配置，先用默认参数初始化一次。"""
    if not _configured:
        setup_logger()
    return logger


@contextmanager
def log_time(action: str, level: str = "INFO") -> Iterator[None]:
    """记录一段代码的耗时；抛异常时记 ``exception`` 并原样抛出。

    >>> with log_time("训练 1 个 epoch"):
    ...     ...
    2026-12-12 15:02:01.123 | INFO | utils:log_time:... | 完成：训练 1 个 epoch（耗时 1.234 s）
    """
    start = time.perf_counter()
    logger.debug("开始：{}", action)
    try:
        yield
    except BaseException:
        logger.exception(
            "失败：{}（耗时 {:.3f} s）", action, time.perf_counter() - start
        )
        raise
    else:
        logger.log(
            level, "完成：{}（耗时 {:.3f} s）", action, time.perf_counter() - start
        )


def check_model_cfg(model_config: "config_pb2.ModelConfig | None") -> list[str]:
    """返回 ModelConfig 违反的所有不变量；空列表表示配置自洽。

    只检查「配置自身是否自洽」，不建层、不碰张量。UI 与 Transformer
    共用这一份规则，避免两处漂移。
    """
    if config_pb2 is None:
        return ["cfg/model_config_pb2 not found; run cfg/generate_proto.sh first"]
    if model_config is None:
        return ["model_config is None"]

    if config_pb2 is None:
        return ["cfg/model_config_pb2 not found; run cfg/generate_proto.sh first"]
    if not isinstance(model_config, config_pb2.ModelConfig):
        return [
            "model_config must be config_pb2.ModelConfig, "
            f"got {type(model_config).__name__}"
        ]

    errors: list[str] = []

    # ---- 核心维度 ----
    if model_config.d_model <= 0:
        errors.append(f"d_model must be > 0, got {model_config.d_model}")
    if model_config.n_head <= 0:
        errors.append(f"n_head must be > 0, got {model_config.n_head}")
    elif model_config.d_model > 0 and model_config.d_model % model_config.n_head != 0:
        errors.append(
            f"d_model ({model_config.d_model}) must be divisible by "
            f"n_head ({model_config.n_head})"
        )
    if model_config.n_layer < 1:
        errors.append(f"n_layer must be >= 1, got {model_config.n_layer}")
    if model_config.d_ffn_factor < 0:
        errors.append(
            "d_ffn_factor must be >= 0 "
            f"(0 = 4 * d_model), got {model_config.d_ffn_factor}"
        )
    if model_config.max_seq_len <= 0:
        errors.append(f"max_seq_len must be > 0, got {model_config.max_seq_len}")

    # ---- 图像 patch 切分 ----
    patch_size = model_config.patch_size or 2   # 0 表示默认 2
    image_size = model_config.image_size or 32  # 0 表示默认 32
    if patch_size <= 0:
        errors.append(f"patch_size must be > 0, got {model_config.patch_size}")
    if image_size <= 0:
        errors.append(f"image_size must be > 0, got {model_config.image_size}")
    if patch_size > 0 and image_size > 0 and image_size % patch_size != 0:
        errors.append(
            f"image_size ({image_size}) must be divisible by "
            f"patch_size ({patch_size})"
        )
    elif patch_size > 0 and image_size > 0:
        if model_config.stem_cct:
            # CCT tokenizer：conv(k3,s1,p1) 保持尺寸，maxpool(k3,s2,p1) 减半
            side = (image_size + 2 - 3) // 1 + 1
            side = (side + 2 - 3) // 2 + 1
        else:
            side = image_size // patch_size
        expected_tokens = side * side
        if model_config.max_seq_len < expected_tokens:
            errors.append(
                f"max_seq_len ({model_config.max_seq_len}) is smaller than the "
                f"token count {expected_tokens}"
            )

    # ---- 注意力 ----
    if not 0.0 <= model_config.attention_dropout < 1.0:
        errors.append(
            "attention_dropout must be in [0, 1), "
            f"got {model_config.attention_dropout}"
        )

    n_kv_head = model_config.n_kv_head
    if n_kv_head < 0:
        errors.append(f"n_kv_head must be >= 0, got {n_kv_head}")
    elif n_kv_head > 0 and model_config.n_head > 0:
        if model_config.n_head % n_kv_head != 0:
            errors.append(
                f"n_head ({model_config.n_head}) must be divisible by "
                f"n_kv_head ({n_kv_head})"
            )

    attention_type = model_config.attention_type
    if attention_type == config_pb2.ATTENTION_TYPE_MHA:
        if n_kv_head not in (0, model_config.n_head):
            errors.append(
                "MHA expects n_kv_head == 0 or n_head "
                f"({model_config.n_head}), got {n_kv_head}"
            )
    elif attention_type == config_pb2.ATTENTION_TYPE_GQA:
        # MQA 已并入 GQA（n_kv_head == 1 就是 MQA）；0 表示「未启用 KV 共享」，
        # 与 GQA 的语义矛盾，因此下界是 1 而不是 0。
        if not 1 <= n_kv_head < model_config.n_head:
            errors.append(
                "GQA expects 1 <= n_kv_head < n_head "
                f"({model_config.n_head}), got {n_kv_head}"
            )
    else:
        errors.append(f"unknown attention_type: {attention_type}")

    # ---- 归一化 / 位置编码 / 初始化 ----
    if model_config.norm_eps < 0:
        errors.append(f"norm_eps must be >= 0, got {model_config.norm_eps}")
    if model_config.rope_theta < 0:
        errors.append(f"rope_theta must be >= 0, got {model_config.rope_theta}")
    if model_config.init_std < 0:
        errors.append(f"init_std must be >= 0, got {model_config.init_std}")

    # ---- 枚举值是否已知（proto3 允许未知枚举值原样保留）----
    for field_name, enum_type, value in (
        ("norm_type", config_pb2.NormType, model_config.norm_type),
        ("activation", config_pb2.ActivationFuncType, model_config.activation),
        (
            "positional_encoding",
            config_pb2.PositionalEncoding,
            model_config.positional_encoding,
        ),
    ):
        try:
            enum_type.Name(value)
        except ValueError:
            errors.append(f"{field_name} has unknown value {value}")

    return errors


# ---------------------------------------------------------------------------
# 演示：python utils.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_logger(level="DEBUG", filename="demo.log", rotation="5 MB")

    logger.debug("DEBUG：变量细节只进文件也无所谓，级别是可调的")
    logger.info("INFO：日志系统就绪")
    logger.warning("WARNING：显存快满了 (98%)")

    with log_time("模拟一个 epoch"):
        time.sleep(0.2)

    try:
        1 / 0
    except ZeroDivisionError:
        logger.exception("ERROR：捕获异常并记录 traceback")

    logger.success("SUCCESS：日志文件在 {}", LOG_FILE)
