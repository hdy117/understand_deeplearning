"""CIFAR-10 分类训练。

用法：
    python train.py                        # 默认配置
    python train.py --config cfg/my.json   # 指定 ModelConfig
    python train.py --epochs 30            # 覆盖 epoch 数
    python train.py --backend naive        # 换回显式 attention 做对照

结构（OOP）：
    TrainConfigBuilder   —— 从 proto / CLI 覆盖项构造训练超参
    ModelConfigBuilder   —— 构造模型超参
    LRSchedulerFactory   —— CosineAnnealingWarmRestarts（10 epoch 一轮）
    Trainer              —— 数据、模型、优化器、训练循环、评估、checkpoint
    main()               —— 只做参数解析与装配

设计要点：
- bf16 autocast（RTX 5080 支持，数值比 fp16 稳，不需要 GradScaler）
- pin_memory + 非阻塞拷贝 + 16 workers + prefetch_factor 8
- torch.compile（实测吞吐 +50%）
- gradient checkpointing（显存 1.38 GB，代价是慢 20-30%）
- loss/精度累加留在 GPU，epoch 末只同步一次
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.optim import AdamW, SGD, Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingWarmRestarts,
    LambdaLR,
    LRScheduler,
)
from torch.utils.tensorboard import SummaryWriter

from cfg import model_config_pb2 as config_pb2
from cfg.config_serializer import (
    load_json,
    make_default,
    save_json,
    to_json,
)
from data import build_dataloaders
from model.model import ImageClassifier, build_classifier
from utils import check_model_cfg, get_logger, setup_logger

logger = get_logger()

ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = ROOT / "experiments"


# ---------------------------------------------------------------------------
# 配置构造
# ---------------------------------------------------------------------------


class ModelConfigBuilder:
    """按实验需要构造 ModelConfig。"""

    @staticmethod
    def build() -> config_pb2.ModelConfig:
        """用户指定：SINUSOIDAL / LayerNorm / ReLU / MHA，d_model=256。"""
        cfg = make_default()
        cfg.d_model = 256
        cfg.n_head = 8
        cfg.n_layer = 8
        cfg.d_ffn_factor = 4
        cfg.max_seq_len = 256
        cfg.vocab_size = 0          # 图像分类不用词表
        cfg.attention_type = config_pb2.ATTENTION_TYPE_MHA
        cfg.causal = False
        cfg.attention_dropout = 0.1
        cfg.activation = config_pb2.ACTIVATION_RELU
        cfg.norm_type = config_pb2.NORM_TYPE_LAYERNORM
        cfg.norm_eps = 1e-5
        cfg.positional_encoding = config_pb2.POSITIONAL_ENCODING_SINUSOIDAL
        cfg.init_std = 0.02
        cfg.gradient_checkpointing = True   # 默认开启：1.38GB vs 4.70GB
        return cfg


class TrainConfigBuilder:
    """按实验需要构造 TrainConfig，并应用 CLI 覆盖。"""

    @staticmethod
    def build(
        *,
        epochs: int | None = None,
        batch_size: int | None = None,
        lr: float | None = None,
        device: str | None = None,
        output_dir: str | Path | None = None,
        lr_scheduler: int | None = None,
        lr_period_epochs: int | None = None,
    ) -> config_pb2.TrainConfig:
        cfg = config_pb2.TrainConfig(
            optimizer=config_pb2.ADAMW,
            lr=3e-4,
            weight_decay=0.05,
            momentum=0.9,       # SGD 才用；AdamW 下忽略
            grad_clip_norm=1.0,
            batch_size=256,
            epochs=40,
            warmup_steps=0,     # 用调度器自身的衰减，不用线性 warmup
            seed=42,
            device="cuda",
            output_dir=str(output_dir or EXPERIMENTS_DIR / "exp005-plain-cosine"),
            # 调度器配置随 TrainConfig 一起落盘（train_config.json）
            lr_scheduler=config_pb2.LR_SCHEDULER_COSINE,
            lr_period_epochs=10,
            lr_eta_min=1e-6,
        )
        if epochs is not None:
            cfg.epochs = epochs
        if batch_size is not None:
            cfg.batch_size = batch_size
        if lr is not None:
            cfg.lr = lr
        if device is not None:
            cfg.device = device
        if lr_scheduler is not None:
            cfg.lr_scheduler = lr_scheduler
        if lr_period_epochs is not None:
            cfg.lr_period_epochs = lr_period_epochs
        return cfg


class LRSchedulerFactory:
    """学习率调度器。

    - ``"warm_restart"``：CosineAnnealingWarmRestarts，每 ``period_epochs``
      个 epoch 重启一次。适合长训练（100+ epoch）；40 epoch 预算下重启
      会把已收敛的权重反复打乱（exp004 实测比 plain cosine 低 1 个点）。
    - ``"cosine"``：普通余弦退火，整个训练只衰减一次。40 epoch 预算下
      的默认选择（exp002 实测最优）。
    - ``"none"``：恒定 lr，只用于对照。

    参数全部来自 ``TrainConfig``（lr_scheduler / lr_period_epochs /
    lr_eta_min），因此每次实验的调度器配置都会随 train_config.json 落盘。
    """

    _PROTO_TO_NAME = {
        config_pb2.LR_SCHEDULER_COSINE: "cosine",
        config_pb2.LR_SCHEDULER_WARM_RESTART: "warm_restart",
        config_pb2.LR_SCHEDULER_NONE: "none",
    }

    def __init__(
        self,
        scheduler: str = "cosine",
        period_epochs: int = 10,
        t_mult: int = 2,
        eta_min: float = 1e-6,
    ) -> None:
        if scheduler not in ("warm_restart", "cosine", "none"):
            raise ValueError(
                f"unknown scheduler {scheduler!r}; "
                "expected warm_restart / cosine / none"
            )
        self.scheduler = scheduler
        self.period_epochs = period_epochs
        self.t_mult = t_mult
        self.eta_min = eta_min

    @classmethod
    def from_train_config(cls, cfg: config_pb2.TrainConfig) -> "LRSchedulerFactory":
        """从 TrainConfig 构造；0 值按 proto 注释里的默认语义解释。"""
        name = cls._PROTO_TO_NAME.get(cfg.lr_scheduler)
        if name is None:
            raise ValueError(f"unknown lr_scheduler enum: {cfg.lr_scheduler}")
        return cls(
            scheduler=name,
            period_epochs=cfg.lr_period_epochs or 10,
            eta_min=cfg.lr_eta_min or 1e-6,
        )

    def build(
        self,
        optimizer: Optimizer,
        steps_per_epoch: int,
        total_epochs: int,
    ) -> LRScheduler:
        if self.scheduler == "none":
            return LambdaLR(optimizer, lambda _: 1.0)

        # 调度器以「步」为粒度，所以周期要换算成步数
        if self.scheduler == "warm_restart":
            t_0 = max(1, self.period_epochs * steps_per_epoch)
            return CosineAnnealingWarmRestarts(
                optimizer, T_0=t_0, T_mult=self.t_mult, eta_min=self.eta_min
            )

        # plain cosine：整个训练一个衰减周期
        total_steps = max(1, total_epochs * steps_per_epoch)
        base_lr = max(optimizer.param_groups[0]["lr"], 1e-12)
        # LambdaLR 返回的是「相对 base_lr 的比例」，先把 eta_min 换算成比例
        eta_ratio = min(1.0, self.eta_min / base_lr)
        return LambdaLR(
            optimizer,
            lambda step: eta_ratio
            + (1.0 - eta_ratio)
            * 0.5
            * (1.0 + math.cos(math.pi * min(1.0, step / total_steps))),
        )


# ---------------------------------------------------------------------------
# 训练统计
# ---------------------------------------------------------------------------


@dataclass
class EpochRecord:
    epoch: int
    train_loss: float
    train_acc: float
    test_loss: float
    test_acc: float
    lr: float
    epoch_time_s: float
    throughput_img_s: float

    def as_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_acc": self.train_acc,
            "test_loss": self.test_loss,
            "test_acc": self.test_acc,
            "lr": self.lr,
            "epoch_time_s": self.epoch_time_s,
            "throughput_img_s": self.throughput_img_s,
        }


@dataclass
class TrainResult:
    best_acc: float
    best_epoch: int
    history: list[EpochRecord] = field(default_factory=list)
    output_dir: str = ""
    n_param: int = 0


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """一次完整的训练运行：数据、模型、优化器、循环、评估、checkpoint。"""

    def __init__(
        self,
        model_cfg: config_pb2.ModelConfig,
        train_cfg: config_pb2.TrainConfig,
        data_dir: Path,
        *,
        attention_backend: str = "sdpa",
        compile_model: bool = True,
        num_workers: int = 16,
        prefetch_factor: int = 8,
    ) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.data_dir = Path(data_dir)
        self.attention_backend = attention_backend
        self.compile_model = compile_model
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor

        # 调度器配置完全来自 TrainConfig，保证随 train_config.json 一起记录
        self.scheduler_factory = LRSchedulerFactory.from_train_config(train_cfg)

        self.device = torch.device(train_cfg.device)
        self.output_dir = Path(train_cfg.output_dir)
        self.history: list[EpochRecord] = []
        self.writer: SummaryWriter | None = None
        self._global_step = 0

    def _save_run_meta(self) -> None:
        """记录跑这一轮时的环境与实现选择，便于复现实验。"""
        import platform

        meta = {
            "torch": torch.__version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cuda_available": torch.cuda.is_available(),
            "device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
            ),
            "gpu_total_memory_gb": (
                round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
                if torch.cuda.is_available()
                else None
            ),
            "attention_backend": self.attention_backend,
            "gradient_checkpointing": bool(self.model_cfg.gradient_checkpointing),
            "torch_compile": self.compile_model,
            "num_workers": self.num_workers,
            "prefetch_factor": self.prefetch_factor,
            "lr_scheduler": self.scheduler_factory.scheduler,
            "lr_scheduler_period_epochs": self.scheduler_factory.period_epochs,
            "lr_scheduler_eta_min": self.scheduler_factory.eta_min,
            "amp": "bf16",
            "seed": self.train_cfg.seed,
        }
        (self.output_dir / "run_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # ---- 装配 ----
    def _set_reproducible(self) -> None:
        torch.manual_seed(self.train_cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.train_cfg.seed)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    def _build_optimizer(self, model: torch.nn.Module) -> Optimizer:
        cfg = self.train_cfg
        if cfg.optimizer == config_pb2.ADAMW:
            return AdamW(
                model.parameters(),
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                betas=(0.9, 0.95),
            )
        if cfg.optimizer == config_pb2.SGD:
            return SGD(
                model.parameters(),
                lr=cfg.lr,
                momentum=cfg.momentum,
                weight_decay=cfg.weight_decay,
                nesterov=True,
            )
        raise ValueError(f"unsupported optimizer: {cfg.optimizer}")

    def setup(self) -> None:
        self._set_reproducible()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 三份实验元数据：模型结构 / 训练超参 / 运行环境
        save_json(
            self.model_cfg,
            self.output_dir / "model_config.json",
            include_defaults=True,
        )
        save_json(
            self.train_cfg,
            self.output_dir / "train_config.json",
            include_defaults=True,
        )
        self._save_run_meta()

        # TensorBoard：曲线写到 <experiment>/tensorboard/
        self.writer = SummaryWriter(log_dir=str(self.output_dir / "tensorboard"))

        logger.info("=" * 70)
        logger.info(
            "device: {}",
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else self.device,
        )
        logger.info("model_config:\n{}", to_json(self.model_cfg))
        logger.info("train_config:\n{}", to_json(self.train_cfg))
        logger.info("attention_backend: {}", self.attention_backend)
        logger.info("gradient_checkpointing: {}", self.model_cfg.gradient_checkpointing)
        logger.info("lr_scheduler: {} (period={} epochs)", self.scheduler_factory.scheduler, self.scheduler_factory.period_epochs)
        logger.info("output_dir: {}", self.output_dir)

        # 数据
        self.train_loader, self.test_loader, self.classes = build_dataloaders(
            self.data_dir,
            batch_size=self.train_cfg.batch_size,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            device=self.device,
        )
        logger.info("classes: {}", self.classes)

        # 模型：patchify 在模型内部（Conv2d stem），数据集只给原图
        self.raw_model: ImageClassifier = build_classifier(
            self.model_cfg,
            n_class=len(self.classes),
            device=self.device,
            patch_size=2,
            image_size=32,
            attention_backend=self.attention_backend,
        )
        self.n_param = sum(p.numel() for p in self.raw_model.parameters())
        logger.info(
            "parameters: {:,} | tokens: {} | ckpt_blocks: {}",
            self.n_param,
            self.raw_model.n_token,
            self.raw_model.gradient_checkpointing,
        )

        # 超参数记进 TensorBoard 的 HPARAMS 面板（方便跨实验对比）
        self.writer.add_hparams(
            {
                "d_model": self.model_cfg.d_model,
                "n_layer": self.model_cfg.n_layer,
                "n_head": self.model_cfg.n_head,
                "batch_size": self.train_cfg.batch_size,
                "lr": self.train_cfg.lr,
                "weight_decay": self.train_cfg.weight_decay,
                "epochs": self.train_cfg.epochs,
                "backend": self.attention_backend,
                "grad_ckpt": int(self.model_cfg.gradient_checkpointing),
            },
            {"hparam/params": float(self.n_param)},
        )

        self.model = torch.compile(self.raw_model) if self.compile_model else self.raw_model

        # 优化器与调度器
        self.optimizer = self._build_optimizer(self.model)
        steps_per_epoch = len(self.train_loader)
        self.scheduler = self.scheduler_factory.build(
            self.optimizer, steps_per_epoch, self.train_cfg.epochs
        )
        self.scaler = GradScaler("cuda", enabled=False)  # bf16 不需要

        logger.info(
            "start training: {} steps/epoch, {} epochs, scheduler={}{}",
            steps_per_epoch,
            self.train_cfg.epochs,
            self.scheduler_factory.scheduler,
            (
                f" (period={self.scheduler_factory.period_epochs} epochs)"
                if self.scheduler_factory.scheduler == "warm_restart"
                else ""
            ),
        )

    # ---- 单步 ----
    def _train_step(self, images: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        images = images.to(self.device, non_blocking=True)
        labels = labels.to(self.device, non_blocking=True)

        with autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(images)
            loss = F.cross_entropy(logits, labels)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.train_cfg.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.train_cfg.grad_clip_norm
            )
        self.optimizer.step()
        self.scheduler.step()
        self._global_step += 1
        return loss.detach(), logits.detach()

    @torch.no_grad()
    def evaluate(self) -> tuple[float, float]:
        self.model.eval()
        total_loss = torch.zeros((), device=self.device)
        correct = torch.zeros((), device=self.device, dtype=torch.long)
        count = 0
        for images, labels in self.test_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            with autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(images)
                loss = F.cross_entropy(logits, labels, reduction="sum")
            total_loss += loss
            correct += (logits.argmax(dim=-1) == labels).sum()
            count += labels.numel()
        self.model.train()
        return total_loss.item() / count, correct.item() / count

    # ---- 单 epoch ----
    def _train_epoch(self, epoch: int) -> EpochRecord:
        self.model.train()
        start = time.perf_counter()
        loss_sum = torch.zeros((), device=self.device)
        correct = torch.zeros((), device=self.device, dtype=torch.long)
        seen = 0

        for images, labels in self.train_loader:
            loss, logits = self._train_step(images, labels)
            # 累加留在 GPU 上，避免每 batch 一次 host 同步
            batch = labels.numel()
            loss_sum += loss * batch
            correct += (logits.argmax(dim=-1) == labels.to(self.device)).sum()
            seen += batch

            # 每 10 步记一次逐 step 曲线（比 epoch 粒度细，看 loss 抖动）
            if self.writer is not None and self._global_step % 10 == 0:
                self.writer.add_scalar(
                    "step/train_loss", loss.item(), self._global_step
                )
                self.writer.add_scalar(
                    "step/lr",
                    self.optimizer.param_groups[0]["lr"],
                    self._global_step,
                )

        torch.cuda.synchronize()
        epoch_time = time.perf_counter() - start
        train_loss = loss_sum.item() / seen
        train_acc = correct.item() / seen
        test_loss, test_acc = self.evaluate()

        # epoch 粒度曲线
        if self.writer is not None:
            self.writer.add_scalar("epoch/train_loss", train_loss, epoch)
            self.writer.add_scalar("epoch/train_acc", train_acc, epoch)
            self.writer.add_scalar("epoch/test_loss", test_loss, epoch)
            self.writer.add_scalar("epoch/test_acc", test_acc, epoch)
            self.writer.add_scalar(
                "epoch/lr", self.optimizer.param_groups[0]["lr"], epoch
            )
            self.writer.add_scalar("epoch/throughput_img_s", seen / epoch_time, epoch)
            self.writer.flush()

        return EpochRecord(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            test_loss=test_loss,
            test_acc=test_acc,
            lr=self.optimizer.param_groups[0]["lr"],
            epoch_time_s=epoch_time,
            throughput_img_s=seen / epoch_time,
        )

    # ---- checkpoint ----
    def _save(self, name: str, record: EpochRecord, best: bool = False) -> None:
        payload = {
            "model_state": self.raw_model.state_dict(),
            "model_config": json.loads(to_json(self.model_cfg)),
            "classes": list(self.classes),
            "epoch": record.epoch,
            "history": [r.as_dict() for r in self.history],
        }
        if best:
            payload["test_acc"] = record.test_acc
        torch.save(payload, self.output_dir / name)

    # ---- 主循环 ----
    def fit(self) -> TrainResult:
        self.setup()
        best_acc, best_epoch = 0.0, 0

        for epoch in range(1, self.train_cfg.epochs + 1):
            record = self._train_epoch(epoch)
            self.history.append(record)

            logger.info(
                "epoch {}/{}: train_loss={:.4f} train_acc={:.4f} | "
                "test_loss={:.4f} test_acc={:.4f} | lr={:.2e} | "
                "{:.1f}s ({:.0f} img/s)",
                epoch,
                self.train_cfg.epochs,
                record.train_loss,
                record.train_acc,
                record.test_loss,
                record.test_acc,
                record.lr,
                record.epoch_time_s,
                record.throughput_img_s,
            )

            if record.test_acc > best_acc:
                best_acc, best_epoch = record.test_acc, epoch
                self._save("best.pt", record, best=True)
                logger.info(
                    "  new best: test_acc={:.4f} -> {}",
                    record.test_acc,
                    self.output_dir / "best.pt",
                )

            self._save("last.pt", record)

        (self.output_dir / "history.json").write_text(
            json.dumps([r.as_dict() for r in self.history], indent=2),
            encoding="utf-8",
        )

        # 最终最优结果也作为标量记进 TensorBoard，便于跨实验横向比较
        if self.writer is not None:
            self.writer.add_scalar("summary/best_test_acc", best_acc, best_epoch)
            self.writer.close()
            self.writer = None

        logger.info("=" * 70)
        logger.info("training done. best test_acc = {:.4f} (epoch {})", best_acc, best_epoch)
        logger.info("checkpoints in {}", self.output_dir)
        logger.info("tensorboard: tensorboard --logdir {}", self.output_dir / "tensorboard")

        return TrainResult(
            best_acc=best_acc,
            best_epoch=best_epoch,
            history=self.history,
            output_dir=str(self.output_dir),
            n_param=self.n_param,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class ArgumentParser:
    # CLI 字符串 -> proto 枚举
    _SCHEDULER_TO_PROTO = {
        "cosine": config_pb2.LR_SCHEDULER_COSINE,
        "warm_restart": config_pb2.LR_SCHEDULER_WARM_RESTART,
        "none": config_pb2.LR_SCHEDULER_NONE,
    }

    @staticmethod
    def parse(argv: list[str]) -> argparse.Namespace:
        p = argparse.ArgumentParser(description="Train a Transformer on CIFAR-10")
        p.add_argument("--config", type=str, default=None, help="ModelConfig JSON path")
        p.add_argument("--data-dir", type=str, default=str(ROOT / "data"))
        p.add_argument("--epochs", type=int, default=None)
        p.add_argument("--batch-size", type=int, default=None)
        p.add_argument("--lr", type=float, default=None)
        p.add_argument("--device", type=str, default=None)
        p.add_argument("--output-dir", type=str, default=None)
        p.add_argument("--backend", choices=("sdpa", "naive"), default="sdpa",
                       help="sdpa=fused flash attention; naive=explicit matrix")
        p.add_argument("--scheduler", choices=("cosine", "warm_restart", "none"),
                       default="cosine",
                       help="cosine=单次余弦衰减（默认）; warm_restart=周期重启")
        p.add_argument("--restart-epochs", type=int, default=10,
                       help="warm_restart 的周期（epoch）")
        p.add_argument("--no-compile", action="store_true", help="关闭 torch.compile")
        return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = ArgumentParser.parse(argv)
    setup_logger(level="INFO")

    model_cfg = ModelConfigBuilder.build()
    if args.config:
        model_cfg = load_json(args.config)

    train_cfg = TrainConfigBuilder.build(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        output_dir=args.output_dir,
        lr_scheduler=ArgumentParser._SCHEDULER_TO_PROTO[args.scheduler],
        lr_period_epochs=args.restart_epochs,
    )

    errors = check_model_cfg(model_cfg)
    if errors:
        logger.error("invalid model config:\n  - {}", "\n  - ".join(errors))
        return 1

    trainer = Trainer(
        model_cfg,
        train_cfg,
        Path(args.data_dir),
        attention_backend=args.backend,

        compile_model=not args.no_compile,
    )
    trainer.fit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
