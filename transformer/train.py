"""CIFAR-10 分类训练。

用法（配置全部来自 cfg/ 下的 JSON，不在代码里改超参）：
    python train.py --model-config cfg/exp008-model.json \
                    --train-config cfg/exp008-train.json

    # 可选运行时参数（不属于训练配置）
    --data-dir 数据集目录（默认 ./data）
    --no-compile 关闭 torch.compile

结构（OOP）：
    ConfigLoader         —— 从 cfg/*.json 读 ModelConfig / TrainConfig
    LRSchedulerFactory   —— 由 TrainConfig.lr_scheduler 决定（cosine / warm_restart / none）
    Trainer              —— 数据、模型、优化器、训练循环、评估、checkpoint
    main()               —— 只做参数解析与装配

attention 后端由 ModelConfig.use_flash_attention 决定：
    true  -> TransformerBlockFlash（fused SDPA）
    false -> TransformerBlock（显式注意力矩阵）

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
import random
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
    SequentialLR,
)
from torch.utils.tensorboard import SummaryWriter

from cfg import model_config_pb2 as config_pb2
from cfg.config_serializer import (
    load_json,
    save_json,
    to_json,
)
from data import build_dataloaders
from model.model import ImageClassifier, build_classifier
from utils import check_model_cfg, get_logger, setup_logger

logger = get_logger()

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------


class ConfigLoader:
    """从 cfg/*.json 读取实验配置。

    约定：每个实验在 cfg/ 下放一对文件
        <name>-model.json   ModelConfig
        <name>-train.json   TrainConfig
    训练脚本只负责加载，不在代码里写任何默认超参。
    """

    @staticmethod
    def load_model(path: str | Path) -> config_pb2.ModelConfig:
        cfg = load_json(Path(path), config_pb2.ModelConfig())
        errors = check_model_cfg(cfg)
        if errors:
            raise ValueError(
                f"invalid model config in {path}:\n  - " + "\n  - ".join(errors)
            )
        return cfg

    @staticmethod
    def load_train(path: str | Path) -> config_pb2.TrainConfig:
        cfg = load_json(Path(path), config_pb2.TrainConfig())
        if cfg.batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {cfg.batch_size}")
        if cfg.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {cfg.epochs}")
        if cfg.optimizer == config_pb2.SGD and cfg.momentum < 0:
            raise ValueError(f"momentum must be >= 0, got {cfg.momentum}")
        return cfg

    @staticmethod
    def attention_backend(model_cfg: config_pb2.ModelConfig) -> str:
        """use_flash_attention -> block 实现。"""
        return "sdpa" if model_cfg.use_flash_attention else "naive"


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
        t_mult: int = 1,
        eta_min: float = 1e-6,
        warmup_steps: int = 0,
    ) -> None:
        if scheduler not in ("warm_restart", "cosine", "none"):
            raise ValueError(
                f"unknown scheduler {scheduler!r}; "
                "expected warm_restart / cosine / none"
            )
        if t_mult < 1:
            raise ValueError(f"t_mult must be >= 1, got {t_mult}")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
        self.scheduler = scheduler
        self.period_epochs = period_epochs
        self.t_mult = t_mult
        self.eta_min = eta_min
        self.warmup_steps = warmup_steps

    @classmethod
    def from_train_config(cls, cfg: config_pb2.TrainConfig) -> "LRSchedulerFactory":
        """从 TrainConfig 构造；0 值按 proto 注释里的默认语义解释。"""
        name = cls._PROTO_TO_NAME.get(cfg.lr_scheduler)
        if name is None:
            raise ValueError(f"unknown lr_scheduler enum: {cfg.lr_scheduler}")
        return cls(
            scheduler=name,
            period_epochs=cfg.lr_period_epochs or 10,
            # 0 表示 1（恒定周期）；>0 时每轮周期乘以该值
            t_mult=cfg.lr_t_mult or 1,
            eta_min=cfg.lr_eta_min or 1e-6,
            warmup_steps=cfg.warmup_steps,
        )

    def build(
        self,
        optimizer: Optimizer,
        steps_per_epoch: int,
        total_epochs: int,
    ) -> LRScheduler:
        total_steps = max(1, total_epochs * steps_per_epoch)
        # 先捕获基准 lr：调度器构造会改写 optimizer 的 lr，
        # 晚读会把 decay 的基准拿错（实测会导致 lr 恒为恒值）。
        base_lr = max(optimizer.param_groups[0]["lr"], 1e-12)

        # 线性 warmup：前 warmup_steps 步 lr 从 base/warmup 线性升到 base，
        # 之后交给主调度器。用 SequentialLR 拼接，主调度器从第 0 步重新计。
        if 0 < self.warmup_steps < total_steps:
            main = self._build_main(
                optimizer,
                steps_per_epoch=steps_per_epoch,
                total_steps=total_steps - self.warmup_steps,
                base_lr=base_lr,
            )
            warmup = LambdaLR(
                optimizer,
                lambda step: (step + 1) / self.warmup_steps,
            )
            return SequentialLR(
                optimizer, [warmup, main], milestones=[self.warmup_steps]
            )

        return self._build_main(
            optimizer,
            steps_per_epoch=steps_per_epoch,
            total_steps=total_steps,
            base_lr=base_lr,
        )

    def _build_main(
        self,
        optimizer: Optimizer,
        *,
        steps_per_epoch: int,
        total_steps: int,
        base_lr: float,
    ) -> LRScheduler:
        if self.scheduler == "none":
            return LambdaLR(optimizer, lambda _: 1.0)

        # 调度器以「步」为粒度，所以周期要换算成步数
        if self.scheduler == "warm_restart":
            t_0 = max(1, self.period_epochs * steps_per_epoch)
            return CosineAnnealingWarmRestarts(
                optimizer, T_0=t_0, T_mult=self.t_mult, eta_min=self.eta_min
            )

        # plain cosine：主调度器覆盖 total_steps（已扣除 warmup）一个衰减周期
        total_steps = max(1, total_steps)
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


def mix_batch(
    images: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    *,
    mixup_alpha: float = 0.8,
    cutmix_alpha: float = 1.0,
    mix_prob: float = 0.5,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """按概率对一个 batch 做 MixUp 或 CutMix，返回 (图像, soft targets)。

    ``mix_prob`` 是「不混、MixUp、CutMix」三选一时触发混合的概率；触发后
    两种混合各占一半。未触发时返回 ``(images, None)``，调用方走普通 CE。

    ``label_smoothing > 0`` 时，先在 one-hot 上做平滑再按 λ 混合，等价于
    对混合后的目标再做一次平滑（线性运算可交换）。
    """
    if mix_prob <= 0.0 or random.random() >= mix_prob:
        return images, None

    batch_size, _, height, width = images.shape
    perm = torch.randperm(batch_size, device=images.device)
    if random.random() < 0.5:
        lam = random.betavariate(mixup_alpha, mixup_alpha)
        mixed = lam * images + (1.0 - lam) * images[perm]
    else:
        lam = random.betavariate(cutmix_alpha, cutmix_alpha)
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
        cut_w = int(width * cut_ratio)
        cut_h = int(height * cut_ratio)
        cx = random.randint(0, width)
        cy = random.randint(0, height)
        x1 = max(cx - cut_w // 2, 0)
        y1 = max(cy - cut_h // 2, 0)
        x2 = min(cx + cut_w // 2, width)
        y2 = min(cy + cut_h // 2, height)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm][:, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (width * height))

    soft = F.one_hot(labels, num_classes=num_classes).float()
    if label_smoothing > 0:
        soft = soft * (1.0 - label_smoothing) + label_smoothing / num_classes
    soft = lam * soft + (1.0 - lam) * soft[perm]
    return mixed, soft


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
        compile_model: bool = True,
        num_workers: int = 16,
        prefetch_factor: int = 8,
    ) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.data_dir = Path(data_dir)
        # attention 后端由模型配置决定，不再接受代码/CLI 覆盖
        self.attention_backend = ConfigLoader.attention_backend(model_cfg)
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
        # 每个 epoch 开头由 _train_epoch 按 mixup_off_epoch 重新设置
        self._mixup_active = bool(train_cfg.use_mixup_cutmix)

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
            "lr_scheduler_t_mult": self.scheduler_factory.t_mult,
            "lr_scheduler_warmup_steps": self.scheduler_factory.warmup_steps,
            "lr_scheduler_eta_min": self.scheduler_factory.eta_min,
            "amp": "bf16",
            "seed": self.train_cfg.seed,
            "augmentation": {
                "randaugment": bool(self.train_cfg.use_randaugment),
                "mixup_cutmix": bool(self.train_cfg.use_mixup_cutmix),
                "mixup_alpha": self.train_cfg.mixup_alpha or 0.8,
                "cutmix_alpha": self.train_cfg.cutmix_alpha or 1.0,
                "mix_prob": self.train_cfg.mix_prob or 0.5,
                "label_smoothing": self.train_cfg.label_smoothing,
                "mixup_off_epoch": self.train_cfg.mixup_off_epoch,
            },
        }
        (self.output_dir / "run_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # ---- 装配 ----
    def _set_reproducible(self) -> None:
        torch.manual_seed(self.train_cfg.seed)
        # MixUp/CutMix 的选择用的是 Python random，必须一起固定
        random.seed(self.train_cfg.seed)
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
        logger.info(
            "augmentation: randaugment={} mixup_cutmix={} (mix_prob={}, mixup_alpha={}, cutmix_alpha={}, label_smoothing={}, mixup_off_epoch={})",
            self.train_cfg.use_randaugment,
            self.train_cfg.use_mixup_cutmix,
            self.train_cfg.mix_prob or 0.5,
            self.train_cfg.mixup_alpha or 0.8,
            self.train_cfg.cutmix_alpha or 1.0,
            self.train_cfg.label_smoothing,
            self.train_cfg.mixup_off_epoch or "never",
        )
        logger.info("output_dir: {}", self.output_dir)

        # 数据
        self.train_loader, self.test_loader, self.classes = build_dataloaders(
            self.data_dir,
            batch_size=self.train_cfg.batch_size,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor,
            device=self.device,
            randaugment=self.train_cfg.use_randaugment,
            normalize=self.train_cfg.use_cifar_norm,
        )
        logger.info("classes: {}", self.classes)

        # 模型：patchify 在模型内部（Conv2d stem），数据集只给原图
        # patch_size / image_size 来自 model_config，不在此硬编码
        self.raw_model: ImageClassifier = build_classifier(
            self.model_cfg,
            n_class=len(self.classes),
            device=self.device,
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

        soft_targets = None
        if self._mixup_active:
            images, soft_targets = mix_batch(
                images,
                labels,
                len(self.classes),
                mixup_alpha=self.train_cfg.mixup_alpha or 0.8,
                cutmix_alpha=self.train_cfg.cutmix_alpha or 1.0,
                mix_prob=self.train_cfg.mix_prob or 0.5,
                label_smoothing=self.train_cfg.label_smoothing,
            )

        with autocast("cuda", dtype=torch.bfloat16):
            logits = self.model(images)
            if soft_targets is None:
                loss = F.cross_entropy(
                    logits,
                    labels,
                    label_smoothing=self.train_cfg.label_smoothing,
                )
            else:
                # MixUp/CutMix 的软标签：手写 soft-target CE，保持 fp32 数值稳定
                log_probs = F.log_softmax(logits.float(), dim=-1)
                loss = -(soft_targets * log_probs).sum(dim=-1).mean()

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
        # MixUp/CutMix 可以按 epoch 关闭（mixup_off_epoch）：末段在干净数据上精修
        self._mixup_active = bool(self.train_cfg.use_mixup_cutmix) and (
            self.train_cfg.mixup_off_epoch == 0
            or epoch < self.train_cfg.mixup_off_epoch
        )
        start = time.perf_counter()
        # 本 epoch 实际使用的起始 lr。history 记录它，而不是 epoch 末
        # scheduler.step() 之后的值——后者属于下一个 epoch 的首个 batch，
        # 否则曲线会错位一个 epoch（restart 看起来发生在前一 epoch）。
        lr_used = self.optimizer.param_groups[0]["lr"]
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
            lr=lr_used,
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
    @staticmethod
    def parse(argv: list[str]) -> argparse.Namespace:
        p = argparse.ArgumentParser(
            description="Train a Transformer on CIFAR-10 from cfg/*.json"
        )
        p.add_argument(
            "--model-config", type=str, required=True,
            help="ModelConfig JSON（如 cfg/exp008-model.json）",
        )
        p.add_argument(
            "--train-config", type=str, required=True,
            help="TrainConfig JSON（如 cfg/exp008-train.json）",
        )
        p.add_argument("--data-dir", type=str, default=str(ROOT / "data"))
        p.add_argument("--no-compile", action="store_true", help="关闭 torch.compile")
        return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = ArgumentParser.parse(argv)
    setup_logger(level="INFO")

    model_cfg = ConfigLoader.load_model(args.model_config)
    train_cfg = ConfigLoader.load_train(args.train_config)
    logger.info("model config: {}", args.model_config)
    logger.info("train config: {}", args.train_config)

    trainer = Trainer(
        model_cfg,
        train_cfg,
        Path(args.data_dir),
        compile_model=not args.no_compile,
    )
    trainer.fit()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
