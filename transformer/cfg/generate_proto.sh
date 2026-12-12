#!/usr/bin/env bash
# 由本目录下的 .proto 生成 Python 绑定（*_pb2.py）与类型桩（*_pb2.pyi）。
#
# 用法：
#   ./cfg/generate_proto.sh                      # 生成 cfg/ 下所有 .proto
#   ./cfg/generate_proto.sh model_config.proto   # 只生成指定文件（相对 cfg/）
#
# 依赖：protoc >= 3.21（--pyi_out 自 3.20 起提供）。
# 产物落在 cfg/ 下，因此 `from cfg import model_config_pb2` 开箱即用。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROTO_DIR="$SCRIPT_DIR"
OUT_DIR="$SCRIPT_DIR"

# ---- 检查 protoc ----
if ! command -v protoc >/dev/null 2>&1; then
    echo "error: 找不到 protoc，请安装 protobuf compiler（>= 3.21）" >&2
    echo "       conda: conda install -c conda-forge protobuf" >&2
    echo "       pip:   pip install grpcio-tools  # 然后可用 python3 -m grpc_tools.protoc" >&2
    exit 1
fi

if ! protoc --help 2>&1 | grep -q -- '--pyi_out'; then
    echo "error: 当前 protoc 不支持 --pyi_out（需要 >= 3.20）：$(protoc --version)" >&2
    exit 1
fi

# ---- 收集 .proto 文件 ----
if [ "$#" -gt 0 ]; then
    protos=("$@")
else
    mapfile -t protos < <(
        cd "$PROTO_DIR" && find . -maxdepth 1 -name '*.proto' -printf '%f\n' | sort
    )
fi

if [ "${#protos[@]}" -eq 0 ]; then
    echo "error: $PROTO_DIR 下没有 .proto 文件" >&2
    exit 1
fi

# ---- 生成 ----
echo "protoc:    $(protoc --version)"
echo "proto_dir: $PROTO_DIR"
echo "out_dir:   $OUT_DIR"

(
    cd "$PROTO_DIR"
    protoc \
        --proto_path=. \
        --python_out="$OUT_DIR" \
        --pyi_out="$OUT_DIR" \
        "${protos[@]}"
)

# ---- 汇报产物 ----
echo "generated:"
shopt -s nullglob
for f in "$OUT_DIR"/*_pb2.py "$OUT_DIR"/*_pb2.pyi; do
    echo "  $f"
done
shopt -u nullglob
