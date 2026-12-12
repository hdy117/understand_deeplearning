"""CIFAR-10 分类训练。

用法：
    python train.py                      # 用 cfg/default.json + TrainConfig 默认值
    python train.py --config cfg/my.json # 指定配置
    python train.py --epochs 30          # 覆盖 epoch

设计要点（为了打满 GPU）：
- bf16 autocast（RTX 5080 支持 bf16，比 fp16 少一个 scaler，数值更稳）
- pin_memory + 非阻塞拷贝 + 16 workers + prefetch_factor 8
- channels_last 无关（序列数据），但 persistent_workers 减少重启开销
- 每步把 loss/精度的累加留在 GPU 张量上，只在 epoch 末同步一次
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import LambdaLR

from cfg import model_config_pb2 as config_pb2
from cfg.config_serializer import (
    CFG_DIR,
    make_default,
    save_json,
    to_json,
)
from data import build_dataloaders
from model.model import ImageClassifier, build_classifier
from utils import get_logger, check_model_cfg, log_time, setup_logger

logger = get_logger()

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


def build_train_config() -> config_pb2.TrainConfig:
    """训练超参，对齐 RTX 5080 Laptop 的实测吞吐。

    conv stem + patch 2（256 tokens）下实测：
        d=256/L=8/bs=256 + bf16 + torch.compile：~1,140 img/s，峰值 9.8GB。
    """
    return config_pb2.TrainConfig(
        optimizer=config_pb2.ADAMW,
        lr=3e-4,
        weight_decay=0.05,
        momentum=0.9,  # SGD 才用；AdamW 下忽略
        grad_clip_norm=1.0,
        batch_size=256,
        epochs=40,
        warmup_steps=300,
        seed=42,
        device="cuda",
        output_dir=str(ROOT / "experiments" / "exp002-conv2x2-d256-l8"),
    )


def build_model_config() -> config_pb2.ModelConfig:
    """用户指定：SINUSOIDAL / LayerNorm / ReLU / MHA，d_model=256。

    patch 2x2 + Conv2d stem -> 16x16=256 个 token，是 patch 4 方案的 4 倍。
    """
    cfg = make_default()
    cfg.d_model = 256
    cfg.n_head = 8
    cfg.n_layer = 8
    cfg.d_ffn_factor = 4
    cfg.max_seq_len = 256
    cfg.vocab_size = 0  # 图像分类不用词表
    cfg.attention_type = config_pb2.ATTENTION_TYPE_MHA
    cfg.causal = False
    cfg.attention_dropout = 0.1
    cfg.activation = config_pb2.ACTIVATION_RELU
    cfg.norm_type = config_pb2.NORM_TYPE_LAYERNORM
    cfg.norm_eps = 1e-5
    cfg.positional_encoding = config_pb2.POSITIONAL_ENCODING_SINUSOIDAL
    cfg.init_std = 0.02
    return cfg


# ---------------------------------------------------------------------------
# 学习率调度：线性 warmup + cosine 衰减
# ---------------------------------------------------------------------------


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


# ---------------------------------------------------------------------------
# 评估
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    device: torch.device,
) -> tuple[float, float]:
    """返回 (loss, accuracy)，两者都在 GPU 上累加、最后同步一次。"""
    model.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    count = 0
    for patches, labels in loader:
        patches = patches.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with autocast("cuda", dtype=torch.bfloat16):
            logits = model(patches)
            loss = F.cross_entropy(logits, labels, reduction="sum")
        total_loss += loss
        correct += (logits.argmax(dim=-1) == labels).sum()
        count += labels.numel()
    model.train()
    return total_loss.item() / count, correct.item() / count


# ---------------------------------------------------------------------------
# 主训练循环
# ---------------------------------------------------------------------------


def train(
    model_cfg: config_pb2.ModelConfig,
    train_cfg: config_pb2.TrainConfig,
    data_dir: Path,
) -> dict:
    device = torch.device(train_cfg.device)
    torch.manual_seed(train_cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(train_cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(train_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(model_cfg, output_dir / "model_config.json")

    logger.info("=" * 70)
    logger.info(
        "device: {}", torch.cuda.get_device_name(0) if device.type == "cuda" else device
    )
    logger.info("model_config:\n{}", to_json(model_cfg))
    logger.info("train_config:\n{}", train_cfg)
    logger.info("output_dir: {}", output_dir)

    # ---- 数据 ----
    train_loader, test_loader, classes = build_dataloaders(
        data_dir,
        batch_size=train_cfg.batch_size,
        num_workers=16,
        prefetch_factor=8,
        device=device,
    )
    logger.info("classes: {}", classes)

    # ---- 模型 ----
    # patchify 在模型内部完成（Conv2d stem），数据集只返回原图。
    raw_model: ImageClassifier = build_classifier(
        model_cfg,
        n_class=len(classes),
        device=device,
        patch_size=2,
        image_size=32,
        stem="conv",
    )
    n_param = sum(p.numel() for p in raw_model.parameters())
    logger.info("parameters: {:,} | tokens: {}", n_param, raw_model.n_token)

    # torch.compile：实测 eager 7.4k img/s -> compiled 11.5k img/s；
    # 显存代价约 +0.6GB（inductor 缓存），换来 GPU 利用率从 ~60% 到 100%。
    model = torch.compile(raw_model)

    # ---- 优化器 ----
    if train_cfg.optimizer == config_pb2.ADAMW:
        optimizer = AdamW(
            model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
            betas=(0.9, 0.95),
        )
    elif train_cfg.optimizer == config_pb2.SGD:
        optimizer = SGD(
            model.parameters(),
            lr=train_cfg.lr,
            momentum=train_cfg.momentum,
            weight_decay=train_cfg.weight_decay,
            nesterov=True,
        )
    else:
        raise ValueError(f"unsupported optimizer: {train_cfg.optimizer}")

    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * train_cfg.epochs
    scheduler = LambdaLR(
        optimizer,
        lambda s: lr_lambda(s, train_cfg.warmup_steps, total_steps),
    )
    scaler = GradScaler("cuda", enabled=False)  # bf16 不需要 scaler

    best_acc = 0.0
    history: list[dict] = []
    global_step = 0

    logger.info(
        "start training: {} steps/epoch, {} epochs, {} total steps, lr={}",
        steps_per_epoch,
        train_cfg.epochs,
        total_steps,
        train_cfg.lr,
    )

    for epoch in range(train_cfg.epochs):
        model.train()
        epoch_start = time.perf_counter()
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        seen = 0

        for patches, labels in train_loader:
            patches = patches.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with autocast("cuda", dtype=torch.bfloat16):
                logits = model(patches)
                loss = F.cross_entropy(logits, labels)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if train_cfg.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), train_cfg.grad_clip_norm
                )
            optimizer.step()
            scheduler.step()

            # 累加留在 GPU 上，避免每个 batch 一次 host 同步
            loss_sum += loss.detach() * labels.numel()
            correct += (logits.argmax(dim=-1) == labels).sum()
            seen += labels.numel()
            global_step += 1

        torch.cuda.synchronize()
        epoch_time = time.perf_counter() - epoch_start
        train_loss = loss_sum.item() / seen
        train_acc = correct.item() / seen

        test_loss, test_acc = evaluate(model, test_loader, device)

        lr_now = scheduler.get_last_lr()[0]
        record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "lr": lr_now,
            "epoch_time_s": epoch_time,
            "throughput_img_s": seen / epoch_time,
        }
        history.append(record)

        logger.info(
            "epoch {}/{}: train_loss={:.4f} train_acc={:.4f} | "
            "test_loss={:.4f} test_acc={:.4f} | lr={:.2e} | "
            "{:.1f}s ({:.0f} img/s)",
            epoch + 1,
            train_cfg.epochs,
            train_loss,
            train_acc,
            test_loss,
            test_acc,
            lr_now,
            epoch_time,
            seen / epoch_time,
        )

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(
                {
                    "model_state": raw_model.state_dict(),
                    "model_config": json.loads(to_json(model_cfg)),
                    "classes": list(classes),
                    "epoch": epoch + 1,
                    "test_acc": test_acc,
                },
                output_dir / "best.pt",
            )
            logger.info(
                "  new best: test_acc={:.4f} -> {}", test_acc, output_dir / "best.pt"
            )

        torch.save(
            {
                "model_state": raw_model.state_dict(),
                "model_config": json.loads(to_json(model_cfg)),
                "classes": list(classes),
                "epoch": epoch + 1,
                "history": history,
            },
            output_dir / "last.pt",
        )

    history_path = output_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    logger.info("=" * 70)
    logger.info("training done. best test_acc = {:.4f}", best_acc)
    logger.info("checkpoints in {}", output_dir)

    return {
        "best_acc": best_acc,
        "history": history,
        "output_dir": str(output_dir),
        "n_param": n_param,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Transformer on CIFAR-10")
    p.add_argument("--config", type=str, default=None, help="ModelConfig JSON path")
    p.add_argument("--data-dir", type=str, default=str(ROOT / "data"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    setup_logger(level="INFO")

    model_cfg = build_model_config()
    train_cfg = build_train_config()

    if args.config:
        from cfg.config_serializer import load_json

        model_cfg = load_json(args.config)

    if args.epochs is not None:
        train_cfg.epochs = args.epochs
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.lr is not None:
        train_cfg.lr = args.lr
    if args.device is not None:
        train_cfg.device = args.device

    errors = check_model_cfg(model_cfg)
    if errors:
        logger.error("invalid model config:\n  - {}", "\n  - ".join(errors))
        return 1

    train(model_cfg, train_cfg, Path(args.data_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
