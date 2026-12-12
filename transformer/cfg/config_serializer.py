"""ModelConfig / TrainConfig 的读写：JSON <-> proto 双向转换。

配置文件统一用 protobuf 的 JSON 映射（``json_format``），而不是 protobuf
二进制：它是纯文本，方便 diff、review、手改，也方便直接用 git 管理。
字段名保持 proto 里的 ``snake_case``，不转 camelCase——配置文件应该和
``model_config.proto`` 长得一样，读文件时不用做两套名字的脑内翻译。

序列化函数对任意 proto message 都成立；``ModelConfig`` 是缺省类型，
``TrainConfig`` 通过显式传入空实例来解析。

默认目录：
    transformer/cfg/            本目录：schema + 序列化代码 + .json / .bin 配置
文件命名约定（UI「保存」按钮自动用）：
    <name>.json   人类可读配置（json 2 proto 的输入）
    <name>.bin    protobuf 二进制（proto 2 json 的输入）

CLI：
    python -m cfg.config_serializer                       # 默认 cfg/default.json
    python -m cfg.config_serializer out.json              # 默认配置 -> out.json
    python -m cfg.config_serializer json2proto in.json    # json -> cfg/<stem>.bin
    python -m cfg.config_serializer proto2json in.bin     # bin -> cfg/<stem>.json
"""

from __future__ import annotations

import sys
from pathlib import Path

from google.protobuf import json_format
from google.protobuf.message import Message

from . import model_config_pb2 as config_pb2

#: 配置目录（本包所在目录，避免受 CWD 影响）
CFG_DIR: Path = Path(__file__).resolve().parent
#: 默认配置名（不含扩展名）
DEFAULT_NAME: str = "default"

#: 默认文件路径
DEFAULT_JSON: Path = CFG_DIR / f"{DEFAULT_NAME}.json"
DEFAULT_BIN: Path = CFG_DIR / f"{DEFAULT_NAME}.bin"

_PROTO_FIELDS = {f.name for f in config_pb2.ModelConfig.DESCRIPTOR.fields}


def ensure_cfg_dir() -> Path:
    """确保 ``cfg/`` 存在；返回它的绝对路径。"""
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    return CFG_DIR


def make_default() -> config_pb2.ModelConfig:
    """一份能直接训练的自洽默认配置。

    proto3 的零值本身并不自洽（``d_model=0``、``n_layer=0`` 都非法），
    所以这里显式给出一套合理的基线，UI 与脚本都以它为起点。

    默认值对齐 CIFAR-10 图像分类：无 vocab（用 patch）、非因果、sinusoidal。
    """
    return config_pb2.ModelConfig(
        d_model=128,
        n_head=8,
        n_layer=6,
        d_ffn_factor=4,
        vocab_size=0,  # 图像分类不用词表；由 patch_dim 决定输入维度
        max_seq_len=64,  # 32/4 = 8 -> 8x8 = 64 个 token
        attention_type=config_pb2.ATTENTION_TYPE_MHA,
        causal=False,
        attention_dropout=0.1,
        activation=config_pb2.ACTIVATION_GELU,
        norm_type=config_pb2.NORM_TYPE_LAYERNORM,
        norm_eps=1e-5,
        positional_encoding=config_pb2.POSITIONAL_ENCODING_SINUSOIDAL,
        init_std=0.02,
    )


# ---------------------------------------------------------------------------
# JSON <-> proto
# ---------------------------------------------------------------------------


def to_json(config: Message, indent: int = 2, include_defaults: bool = False) -> str:
    """任意 proto message -> JSON 文本。

    ``include_defaults=False``（默认）只输出显式设置过的字段；
    实验记录场景传 ``True``，把零值字段（如 ``lr_scheduler=COSINE``）
    也写出来，避免"配置里没写"和"用了默认值"无法区分。
    """
    return json_format.MessageToJson(
        config,
        including_default_value_fields=include_defaults,
        preserving_proto_field_name=True,
        indent=indent,
    )


def from_json(text: str, message: Message | None = None) -> Message:
    """JSON 文本 -> proto message。

    ``message`` 缺省解析为 ``ModelConfig``（兼容旧调用）；传入空的
    ``TrainConfig()`` 等实例即可解析其它类型。未知字段直接报错，避免
    拼错的键被静默吞掉。
    """
    target = message if message is not None else config_pb2.ModelConfig()
    json_format.Parse(text, target, ignore_unknown_fields=False)
    return target


def to_binary(config: Message) -> bytes:
    return config.SerializeToString()


def from_binary(data: bytes, message: Message | None = None) -> Message:
    target = message if message is not None else config_pb2.ModelConfig()
    target.ParseFromString(data)
    return target


# ---------------------------------------------------------------------------
# 文件读写
# ---------------------------------------------------------------------------


def load_json(path: str | Path, message: Message | None = None) -> Message:
    return from_json(Path(path).read_text(encoding="utf-8"), message)


def save_json(
    config: Message,
    path: str | Path | None = None,
    *,
    include_defaults: bool = False,
) -> Path:
    """保存任意 proto message 为 JSON；path 缺省写 ``cfg/default.json``。

    实验记录用 ``include_defaults=True``，让零值字段也落盘。
    """
    path = Path(path) if path is not None else DEFAULT_JSON
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        to_json(config, include_defaults=include_defaults) + "\n", encoding="utf-8"
    )
    return path


def load_binary(path: str | Path) -> config_pb2.ModelConfig:
    return from_binary(Path(path).read_bytes())


def save_binary(
    config: config_pb2.ModelConfig, path: str | Path | None = None
) -> Path:
    """保存 protobuf 二进制；缺省写 ``cfg/default.bin``。"""
    path = Path(path) if path is not None else DEFAULT_BIN
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_binary(config))
    return path


def json_to_proto(json_path: str | Path, bin_path: str | Path | None = None) -> Path:
    """``.json`` -> ``.bin``；缺省输出到 ``cfg/<stem>.bin``。"""
    json_path = Path(json_path)
    bin_path = Path(bin_path) if bin_path is not None else CFG_DIR / f"{json_path.stem}.bin"
    return save_binary(load_json(json_path), bin_path)


def proto_to_json(bin_path: str | Path, json_path: str | Path | None = None) -> Path:
    """``.bin`` -> ``.json``；缺省输出到 ``cfg/<stem>.json``。"""
    bin_path = Path(bin_path)
    json_path = (
        Path(json_path) if json_path is not None else CFG_DIR / f"{bin_path.stem}.json"
    )
    return save_json(load_binary(bin_path), json_path)


def set_field(config: config_pb2.ModelConfig, name: str, value) -> None:
    """按 proto 字段名赋值；字段不存在时报 ``KeyError`` 并列出全部合法名。"""
    if name not in _PROTO_FIELDS:
        raise KeyError(
            f"unknown ModelConfig field {name!r}; "
            f"valid fields: {', '.join(sorted(_PROTO_FIELDS))}"
        )
    setattr(config, name, value)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _usage() -> str:
    return (
        "usage:\n"
        "  python config_serializer.py                        # 默认配置 -> cfg/default.json\n"
        "  python config_serializer.py out.json               # 默认配置 -> out.json\n"
        "  python config_serializer.py json2proto in.json [out.bin]\n"
        "  python config_serializer.py proto2json in.bin  [out.json]\n"
    )


def main(argv: list[str]) -> int:
    ensure_cfg_dir()
    if not argv:
        target = save_json(make_default())
        print(f"wrote default config to {target}")
        return 0

    command = argv[0]
    if command == "json2proto":
        if len(argv) < 2:
            print(_usage(), file=sys.stderr)
            return 2
        out = json_to_proto(argv[1], argv[2] if len(argv) > 2 else None)
        print(f"json -> proto: {argv[1]} -> {out}")
        return 0

    if command == "proto2json":
        if len(argv) < 2:
            print(_usage(), file=sys.stderr)
            return 2
        out = proto_to_json(argv[1], argv[2] if len(argv) > 2 else None)
        print(f"proto -> json: {argv[1]} -> {out}")
        return 0

    # 单个参数视为输出 json 路径
    target = save_json(make_default(), command)
    print(f"wrote default config to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
