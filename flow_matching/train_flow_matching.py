from numpy import fabs

from utils import get_logger, set_seed, Timer
from config import (
    FlowMatchingTrainConfig,
    FMConfig,
    DataConfig,
    FlowMatchingModelConfig,
    SAMPLES_PER_CLASS,
)
from dataset import ImgDataset
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from flow_matching import FlowMatching, load_flow_state_dict
from vae import VAE, load_vae_from_ckpt
from pathlib import Path
import torchvision
from dataclasses import asdict, dataclass
import argparse, os
import copy

logger = get_logger()


@dataclass
class TrainFMMeta:
    best_loss: float = 1e12
    next_epoch: int = 0


class TrainFlowMatching(nn.Module):
    def __init__(self, fm_cfg: FMConfig = None):
        super().__init__()

        # check flow matching cofnig
        self.fm_cfg: FMConfig = fm_cfg

        if self.fm_cfg is None:
            err = "Flow matching config is not provided."
            logger.error(err)
            raise ValueError(err)

        self.data_cfg: DataConfig = self.fm_cfg.data_cfg
        self.model_cfg: FlowMatchingModelConfig = self.fm_cfg.fm_model_cfg
        self.train_cfg: FlowMatchingTrainConfig = self.fm_cfg.train_cfg
        if self.train_cfg.decoder_loss_weight < 0:
            raise ValueError("decoder_loss_weight must be non-negative")
        if not 0.0 <= self.train_cfg.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        if not 0.0 <= self.train_cfg.null_label_prob < 1.0:
            raise ValueError("null_label_prob must be in [0, 1)")
        if self.train_cfg.guidance_scale < 0.0:
            raise ValueError("guidance_scale must be non-negative")
        if self.train_cfg.scheduler_t0_epochs <= 0:
            raise ValueError("scheduler_t0_epochs must be positive")
        if self.train_cfg.scheduler_t_mult <= 0:
            raise ValueError("scheduler_t_mult must be positive")
        if self.data_cfg.image_size != self.train_cfg.img_size:
            raise ValueError(
                f"DataConfig.image_size={self.data_cfg.image_size} does not match "
                f"FlowMatchingTrainConfig.img_size={self.train_cfg.img_size}"
            )

        # set random seed
        set_seed(self.fm_cfg.train_cfg.seed)

        # dataset and dataloader
        train_dataset = ImgDataset(
            data_dir=self.data_cfg.train_dir, data_config=self.data_cfg
        )
        test_dataset = ImgDataset(
            data_dir=self.data_cfg.test_dir, data_config=self.data_cfg
        )
        self.train_dataloader = DataLoader(
            dataset=train_dataset,
            batch_size=self.train_cfg.batch_size,
            num_workers=self.train_cfg.num_workers,
            pin_memory=True,
            shuffle=True,
            persistent_workers=self.train_cfg.num_workers > 0,
        )

        self.test_dataloader = DataLoader(
            dataset=test_dataset,
            batch_size=self.train_cfg.batch_size,
            num_workers=self.train_cfg.num_workers,
            pin_memory=True,
            shuffle=False,
            persistent_workers=self.train_cfg.num_workers > 0,
        )

        # model
        self.flow_net: FlowMatching = FlowMatching(
            model_config=self.model_cfg, device=self.train_cfg.device
        )
        self.ema_flow_net: FlowMatching | None = None
        self.ema_steps: int = 0
        if self.train_cfg.ema_decay > 0:
            self.ema_flow_net = copy.deepcopy(self.flow_net).eval()
            for parameter in self.ema_flow_net.parameters():
                parameter.requires_grad_(False)
            logger.info(f"EMA enabled with decay={self.train_cfg.ema_decay}")
        self.output_dir = Path(self.train_cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.flow_net_path = self.output_dir / "flow_matching_epoch.pt"
        self.flow_net_eval_img = self.output_dir / "flow_matching_epoch.png"
        self.flow_net_path_best = self.output_dir / "flow_matching_best.pt"
        self.flow_net_eval_img_best = self.output_dir / "flow_matching_best.png"
        self.train_meta: TrainFMMeta = TrainFMMeta()

        # load vae model for encoder and decoder
        self.vae: VAE = None
        self.vae_ckpt_path = Path(self.train_cfg.vae_checkpoint)
        self.vae = load_vae_from_ckpt(self.vae_ckpt_path)
        if self.vae is None:
            err = f"Failed to load vae model from {self.vae_ckpt_path}"
            logger.error(err)
            raise ValueError(err)

        # vae to cuda and to eval mode
        self.vae = self.vae.to(self.train_cfg.device)
        self.vae.eval()
        # The decoder participates in the endpoint reconstruction loss, but
        # its weights remain frozen. Autograd still tracks gradients with
        # respect to the predicted latent endpoint.
        for parameter in self.vae.parameters():
            parameter.requires_grad_(False)
        if self.vae.image_size != self.train_cfg.img_size:
            raise ValueError(
                f"{self.vae_ckpt_path} expects {self.vae.image_size}x"
                f"{self.vae.image_size} images, but training is configured for "
                f"{self.train_cfg.img_size}x{self.train_cfg.img_size}; retrain "
                "the VAE with the current data"
            )
        if self.vae.latent_channels != self.model_cfg.latent_channels:
            raise ValueError(
                f"VAE latent_channels={self.vae.latent_channels} does not match "
                "FlowMatchingModelConfig.latent_channels="
                f"{self.model_cfg.latent_channels}"
            )
        expected_tokens = self.vae.latent_size * self.vae.latent_size
        if self.model_cfg.num_tokens != expected_tokens:
            raise ValueError(
                f"FlowMatchingModelConfig.num_tokens={self.model_cfg.num_tokens} "
                "does not match VAE latent grid "
                f"{self.vae.latent_size}x{self.vae.latent_size}="
                f"{expected_tokens} tokens"
            )

        # The VAE was trained with a small KL weight, so its latent channels do
        # not share the standard-normal scale assumed by the flow source.  The
        # default works in a whitened coordinate system; the ablation can keep
        # the original VAE coordinates by using identity statistics.
        if self.train_cfg.use_latent_normalization:
            latent_mean, latent_std = self._estimate_latent_stats()
        else:
            latent_mean = torch.zeros(
                1,
                1,
                self.model_cfg.latent_channels,
                dtype=torch.float32,
                device=self.train_cfg.device,
            )
            latent_std = torch.ones_like(latent_mean)
            logger.info("per-channel latent normalization disabled")
        self.register_buffer("latent_mean", latent_mean)
        self.register_buffer("latent_std", latent_std)
        logger.info(
            "latent_mean: "
            f"{[round(value, 6) for value in latent_mean.flatten().tolist()]}"
        )
        logger.info(
            "latent_std: "
            f"{[round(value, 6) for value in latent_std.flatten().tolist()]}"
        )

        # loss function
        self.loss_fn = F.mse_loss

        # optimzer
        self.optimizer = torch.optim.AdamW(
            self.flow_net.parameters(),
            lr=self.train_cfg.lr,
            weight_decay=1e-3,
        )

        # scheduler.step() runs once per complete training pass, so T_0 and
        # T_mult are measured in epochs.
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer=self.optimizer,
            T_0=self.train_cfg.scheduler_t0_epochs,
            T_mult=self.train_cfg.scheduler_t_mult,
            eta_min=self.train_cfg.lr * 0.05,
        )

        # timer
        self.timer = Timer()

    def _estimate_latent_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-channel mean/std of the VAE latents used by Flow."""
        channel_count = self.model_cfg.latent_channels
        latent_sum = torch.zeros(
            channel_count,
            dtype=torch.float64,
            device=self.train_cfg.device,
        )
        latent_square_sum = torch.zeros_like(latent_sum)
        sample_count = 0
        timer = Timer()
        timer.start()

        with torch.inference_mode():
            for img_batch, _ in self.train_dataloader:
                img_batch = img_batch.to(self.train_cfg.device, non_blocking=True)
                latent_batch = self.vae.encode_tokens(
                    img_batch,
                    sample_latent=self.train_cfg.sample_latent,
                ).reshape(-1, channel_count)
                latent_batch = latent_batch.to(torch.float64)
                latent_sum += latent_batch.sum(dim=0)
                latent_square_sum += latent_batch.square().sum(dim=0)
                sample_count += latent_batch.shape[0]

        if sample_count == 0:
            raise RuntimeError("cannot estimate latent statistics from an empty loader")

        mean = latent_sum / sample_count
        variance = torch.clamp(
            latent_square_sum / sample_count - mean.square(),
            min=1e-8,
        )
        std = variance.sqrt()
        elapsed = timer.stop()
        logger.info(
            f"estimated VAE latent statistics from {sample_count} token values "
            f"in {elapsed} s"
        )
        return (
            mean.float().reshape(1, 1, channel_count),
            std.float().reshape(1, 1, channel_count),
        )

    def normalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Map VAE latents into the standard-normal-scale flow coordinates."""
        return (latents - self.latent_mean) / self.latent_std

    def denormalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Map flow coordinates back to the VAE decoder's latent scale."""
        return latents * self.latent_std + self.latent_mean

    def train_model(self):
        # train
        for epoch in range(self.train_meta.next_epoch, self.train_cfg.epoches):
            logger.info(f"=================")
            logger.info(f"current epoch:{epoch}, total:{self.train_cfg.epoches}")

            accu_loss = 0.0
            accu_velocity_loss = 0.0
            accu_decoder_loss = 0.0
            self.timer.start()
            self.flow_net.train()

            for index, (img_batch, label_batch) in enumerate(self.train_dataloader):
                # load batches from dataloader and send to device
                img_batch: torch.Tensor = img_batch.to(self.train_cfg.device)
                label_batch: torch.Tensor = label_batch.to(self.train_cfg.device)

                # shape
                B = img_batch.shape[0]

                # Encode each image into the VAE's latent token grid.
                with torch.no_grad():
                    x1 = self.normalize_latents(
                        self.vae.encode_tokens(
                            img_batch,
                            sample_latent=self.train_cfg.sample_latent,
                        )
                    )

                # Sample an independent continuous time for every example.
                x0 = torch.randn_like(x1, device=x1.device)
                T = torch.rand((B, 1), device=x1.device)
                xt, target_velocity = self.flow_net.get_xt_and_xt_dot(
                    x0=x0,
                    x1=x1,
                    T=T,
                )

                # Classifier-free guidance label dropout: a random subset of
                # each batch trains the unconditional field through the same
                # network, so sampling can extrapolate between the two.
                if self.train_cfg.null_label_prob > 0.0:
                    drop_mask = (
                        torch.rand(B, device=label_batch.device)
                        < self.train_cfg.null_label_prob
                    )
                    cond_label_batch = label_batch.masked_fill(
                        drop_mask[:, None], 0.0
                    )
                else:
                    cond_label_batch = label_batch

                # Keep velocity prediction in BF16 and the loss in float32.
                device_type = torch.device(self.train_cfg.device).type
                autocast_enabled = self.train_cfg.amp and device_type == "cuda"
                with torch.autocast(
                    device_type=device_type,
                    dtype=torch.bfloat16,
                    enabled=autocast_enabled,
                ):
                    pred_velocity = self.flow_net.forward(xt, T, cond_label_batch)
                    velocity_loss = self.loss_fn(
                        pred_velocity.float(), target_velocity.float()
                    )
                    if self.train_cfg.decoder_loss_weight > 0:
                        # For the straight-line Flow Matching path, the
                        # remaining displacement from x_t to the endpoint is
                        # (1-t). The predicted endpoint is therefore a
                        # differentiable one-step estimate of x_1.
                        predicted_endpoint = (
                            xt + (1.0 - T[:, None, :]) * pred_velocity
                        )
                        decoded_endpoint = self.vae.decode_tokens(
                            self.denormalize_latents(predicted_endpoint)
                        )
                        decoder_loss = self.loss_fn(
                            decoded_endpoint.float(), img_batch.float()
                        )
                    else:
                        decoder_loss = velocity_loss.new_zeros(())
                    loss = velocity_loss + (
                        self.train_cfg.decoder_loss_weight * decoder_loss
                    )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.flow_net.parameters(),
                    max_norm=1.0,
                )
                self.optimizer.step()
                self._update_ema()

                # save train meta
                accu_loss = accu_loss + loss.item()
                accu_velocity_loss = accu_velocity_loss + velocity_loss.item()
                accu_decoder_loss = accu_decoder_loss + decoder_loss.item()

            mean_loss = accu_loss / max(len(self.train_dataloader), 1)
            mean_velocity_loss = accu_velocity_loss / max(len(self.train_dataloader), 1)
            mean_decoder_loss = accu_decoder_loss / max(len(self.train_dataloader), 1)
            logger.info(
                f"epoch:{epoch}, mean loss:{mean_loss:.6f}, "
                f"velocity:{mean_velocity_loss:.6f}, "
                f"decoder:{mean_decoder_loss:.6f}"
            )

            # Advance the schedule and resume position before saving any
            # checkpoint, including the best checkpoint.
            self.scheduler.step()
            self.train_meta.next_epoch = epoch + 1

            # Save the best model under the same post-epoch state as the
            # regular checkpoint so resuming never repeats a completed epoch.
            if (epoch >= self.train_cfg.epoches * 0.5) and (
                mean_loss < self.train_meta.best_loss
            ):
                self.train_meta.best_loss = mean_loss
                self.save_checkpoint(self.flow_net_path_best)
                self.sample(
                    flow_net=self._sampling_flow_net(),
                    img_path=self.flow_net_eval_img_best,
                )
                logger.info(f"best loss:{self.train_meta.best_loss}")

            # save ckpt and sample
            self.save_checkpoint(self.flow_net_path)
            self.sample(
                flow_net=self._sampling_flow_net(),
                img_path=self.flow_net_eval_img,
            )

            elsaped = self.timer.stop()
            logger.info(f"""epoch:{epoch} time:{elsaped} s""")

    def _update_ema(self) -> None:
        """Update EMA weights with a short warmup for early optimizer steps."""
        if self.ema_flow_net is None:
            return
        self.ema_steps += 1
        # Avoid an EMA dominated by the random initialization during the first
        # few updates.  After warmup, use the configured long-horizon decay.
        warmup_decay = (1.0 + self.ema_steps) / (10.0 + self.ema_steps)
        decay = min(self.train_cfg.ema_decay, warmup_decay)
        with torch.no_grad():
            for ema_parameter, parameter in zip(
                self.ema_flow_net.parameters(),
                self.flow_net.parameters(),
                strict=True,
            ):
                ema_parameter.lerp_(parameter.detach(), 1.0 - decay)

    def _sampling_flow_net(self) -> FlowMatching:
        """Return EMA weights for sampling when EMA is enabled."""
        return self.ema_flow_net if self.ema_flow_net is not None else self.flow_net

    @torch.inference_mode()
    def sample(
        self,
        flow_net: FlowMatching,
        img_path: str = None,
        guidance_scale: float | None = None,
    ):
        img_path = Path(img_path) if img_path is not None else self.flow_net_eval_img
        guidance_scale = (
            self.train_cfg.guidance_scale
            if guidance_scale is None
            else guidance_scale
        )

        # eval only
        flow_net.eval()

        # sampling
        one_step = 1.0 / self.model_cfg.total_steps
        batch_size = self.model_cfg.category_num * SAMPLES_PER_CLASS
        token_count = self.vae.latent_size * self.vae.latent_size
        label_batch = torch.eye(
            self.model_cfg.category_num,
            device=self.train_cfg.device,
        ).repeat_interleave(SAMPLES_PER_CLASS, dim=0)
        sampling_generator = torch.Generator(device=self.train_cfg.device).manual_seed(
            self.model_cfg.sampling_seed
        )
        latent = torch.randn(
            size=[batch_size, token_count, self.model_cfg.latent_channels],
            device=self.train_cfg.device,
            generator=sampling_generator,
        )

        # Integrate the learned velocity field from t=0 to t=1.
        for step in range(self.model_cfg.total_steps):
            T = torch.full(
                size=[batch_size, 1],
                fill_value=step * one_step,
                device=self.train_cfg.device,
            )
            velocity = flow_net.forward_with_guidance(
                latent,
                T,
                label_batch,
                guidance_scale,
            )
            latent = latent + one_step * velocity

        img = self.vae.decode_tokens(self.denormalize_latents(latent))
        torchvision.utils.save_image(img, img_path, nrow=SAMPLES_PER_CLASS)
        logger.info(f"save {img_path} (guidance_scale={guidance_scale:g})")

    def save_checkpoint(self, out_path: str | Path = None):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = out_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "next_epoch": self.train_meta.next_epoch,
                "best_loss": self.train_meta.best_loss,
                "model": self.flow_net.state_dict(),
                "ema_model": (
                    self.ema_flow_net.state_dict()
                    if self.ema_flow_net is not None
                    else None
                ),
                "ema_steps": self.ema_steps,
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "fm_model_config": asdict(self.model_cfg),
                "fm_train_config": asdict(self.train_cfg),
                "vae_checkpoint": str(self.vae_ckpt_path),
                "sample_latent": self.train_cfg.sample_latent,
                "latent_mean": self.latent_mean.cpu(),
                "latent_std": self.latent_std.cpu(),
            },
            temporary_path,
        )
        temporary_path.replace(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        nargs="?",
        const="best",
        default=None,
        help=(
            "resume from a checkpoint; omit the value to use "
            "the configured output directory's flow_matching_best.pt"
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="override FlowMatchingTrainConfig.epoches for this run",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="override the checkpoint and sample output directory",
    )
    parser.add_argument(
        "--num-tokens",
        type=int,
        default=None,
        help="override FlowMatchingModelConfig.num_tokens for this run",
    )
    parser.add_argument(
        "--latent-channels",
        type=int,
        default=None,
        help="override FlowMatchingModelConfig.latent_channels for this run",
    )
    parser.add_argument(
        "--d-model",
        type=int,
        default=None,
        help="override FlowMatchingModelConfig.d_model for this run",
    )
    parser.add_argument(
        "--n-head",
        type=int,
        default=None,
        help="override FlowMatchingModelConfig.n_head for this run",
    )
    parser.add_argument(
        "--n-layer",
        type=int,
        default=None,
        help="override FlowMatchingModelConfig.n_layer for this run",
    )
    parser.add_argument(
        "--total-steps",
        type=int,
        default=None,
        help="override FlowMatchingModelConfig.total_steps for sampling",
    )
    parser.add_argument(
        "--position-embedding",
        choices=("1d", "2d"),
        default=None,
        help="override FlowMatchingModelConfig.position_embedding for this run",
    )
    parser.add_argument(
        "--input-adapter",
        choices=("linear", "conv2d", "conv_concat"),
        default=None,
        help="override FlowMatchingModelConfig.input_adapter for this run",
    )
    parser.add_argument(
        "--output-adapter",
        choices=("linear", "conv2d"),
        default=None,
        help="override FlowMatchingModelConfig.output_adapter for this run",
    )
    parser.add_argument(
        "--conditioning",
        choices=("ada_ln_zero", "token_inject"),
        default=None,
        help=(
            "override FlowMatchingModelConfig.conditioning; ada_ln_zero is the "
            "per-layer AdaLN modulation, token_inject folds the same time/class "
            "condition into the token stream through plain blocks"
        ),
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="trade additional compute for lower Transformer activation memory",
    )
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        default=None,
        help="override the frozen VAE checkpoint used for encoding and decoding",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="override FlowMatchingTrainConfig.batch_size for this run",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="override FlowMatchingTrainConfig.num_workers for this run",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help=(
            "override DataConfig.data_dir; the directory must contain train/ "
            "and test/ splits"
        ),
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="override FlowMatchingTrainConfig.lr for this run",
    )
    parser.add_argument(
        "--sample-latent",
        action="store_true",
        help=(
            "train Flow on posterior samples instead of deterministic VAE "
            "posterior means"
        ),
    )
    normalization_group = parser.add_mutually_exclusive_group()
    normalization_group.add_argument(
        "--latent-normalization",
        dest="use_latent_normalization",
        action="store_true",
        help="enable per-channel latent mean/std normalization",
    )
    normalization_group.add_argument(
        "--no-latent-normalization",
        dest="use_latent_normalization",
        action="store_false",
        help=(
            "disable per-channel latent mean/std normalization and train in "
            "the VAE posterior-sample coordinate system (the default)"
        ),
    )
    parser.set_defaults(use_latent_normalization=None)
    parser.add_argument(
        "--decoder-loss-weight",
        type=float,
        default=None,
        help=(
            "weight for the frozen-VAE endpoint reconstruction loss; zero "
            "keeps standard velocity-only Flow Matching"
        ),
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=None,
        help=(
            "enable EMA sampling with the given decay in [0,1); "
            "for example 0.9999"
        ),
    )
    parser.add_argument(
        "--null-label-prob",
        type=float,
        default=None,
        help=(
            "classifier-free guidance label dropout probability in [0,1); "
            "for example 0.1"
        ),
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=None,
        help=(
            "classifier-free guidance weight used for sampling previews and "
            "checkpoint sampling; 1.0 is plain conditional sampling"
        ),
    )
    parser.add_argument(
        "--reset-best-loss",
        action="store_true",
        help=(
            "clear the resumed best loss so a new fine-tuning phase tracks "
            "its own best checkpoint"
        ),
    )
    args = parser.parse_args()

    fm_cfg = FMConfig()
    if args.epochs is not None:
        if args.epochs <= 0:
            parser.error("--epochs must be positive")
        fm_cfg.train_cfg.epoches = args.epochs
    if args.output_dir is not None:
        fm_cfg.train_cfg.output_dir = str(args.output_dir)
    if args.vae_checkpoint is not None:
        fm_cfg.train_cfg.vae_checkpoint = str(args.vae_checkpoint)
    if args.num_tokens is not None:
        if args.num_tokens <= 0:
            parser.error("--num-tokens must be positive")
        fm_cfg.fm_model_cfg.num_tokens = args.num_tokens
    if args.latent_channels is not None:
        if args.latent_channels <= 0:
            parser.error("--latent-channels must be positive")
        fm_cfg.fm_model_cfg.latent_channels = args.latent_channels
    if args.d_model is not None:
        if args.d_model <= 0:
            parser.error("--d-model must be positive")
        fm_cfg.fm_model_cfg.d_model = args.d_model
    if args.n_head is not None:
        if args.n_head <= 0:
            parser.error("--n-head must be positive")
        fm_cfg.fm_model_cfg.n_head = args.n_head
    if args.n_layer is not None:
        if args.n_layer <= 0:
            parser.error("--n-layer must be positive")
        fm_cfg.fm_model_cfg.n_layer = args.n_layer
    if args.total_steps is not None:
        if args.total_steps <= 0:
            parser.error("--total-steps must be positive")
        fm_cfg.fm_model_cfg.total_steps = args.total_steps
    if args.position_embedding is not None:
        fm_cfg.fm_model_cfg.position_embedding = args.position_embedding
    if args.input_adapter is not None:
        fm_cfg.fm_model_cfg.input_adapter = args.input_adapter
    if args.output_adapter is not None:
        fm_cfg.fm_model_cfg.output_adapter = args.output_adapter
    if args.conditioning is not None:
        fm_cfg.fm_model_cfg.conditioning = args.conditioning
    if args.gradient_checkpointing:
        fm_cfg.fm_model_cfg.gradient_checkpointing = True
    if args.batch_size is not None:
        if args.batch_size <= 0:
            parser.error("--batch-size must be positive")
        fm_cfg.train_cfg.batch_size = args.batch_size
    if args.num_workers is not None:
        if args.num_workers < 0:
            parser.error("--num-workers must be non-negative")
        fm_cfg.train_cfg.num_workers = args.num_workers
    if args.data_dir is not None:
        fm_cfg.data_cfg = DataConfig(data_dir=str(args.data_dir))
    if args.lr is not None:
        if args.lr <= 0:
            parser.error("--lr must be positive")
        fm_cfg.train_cfg.lr = args.lr
    if args.sample_latent:
        fm_cfg.train_cfg.sample_latent = True
    if args.use_latent_normalization is not None:
        fm_cfg.train_cfg.use_latent_normalization = args.use_latent_normalization
    if args.decoder_loss_weight is not None:
        if args.decoder_loss_weight < 0:
            parser.error("--decoder-loss-weight must be non-negative")
        fm_cfg.train_cfg.decoder_loss_weight = args.decoder_loss_weight
    if args.ema_decay is not None:
        if not 0.0 <= args.ema_decay < 1.0:
            parser.error("--ema-decay must be in [0, 1)")
        fm_cfg.train_cfg.ema_decay = args.ema_decay
    if args.null_label_prob is not None:
        if not 0.0 <= args.null_label_prob < 1.0:
            parser.error("--null-label-prob must be in [0, 1)")
        fm_cfg.train_cfg.null_label_prob = args.null_label_prob
    if args.guidance_scale is not None:
        if args.guidance_scale < 0.0:
            parser.error("--guidance-scale must be non-negative")
        fm_cfg.train_cfg.guidance_scale = args.guidance_scale
    # A sampled-latent checkpoint carries its coordinate contract.  Read that
    # small metadata field before constructing the trainer so latent statistics
    # are estimated in the same space when a run is resumed without repeating
    # the CLI flag.
    resume_path: Path | None = None
    if args.resume is not None:
        resume_path = Path(
            os.path.join(
                fm_cfg.train_cfg.output_dir,
                "flow_matching_best.pt",
            )
            if args.resume == "best"
            else args.resume
        )
        if resume_path.exists():
            resume_checkpoint = torch.load(
                resume_path,
                map_location="cpu",
                weights_only=False,
            )
            # A Flow checkpoint is only meaningful on top of the VAE it was
            # trained against, so a resume inherits that path unless the CLI
            # overrides it.
            saved_vae_checkpoint = resume_checkpoint.get("vae_checkpoint")
            if args.vae_checkpoint is None and saved_vae_checkpoint:
                fm_cfg.train_cfg.vae_checkpoint = str(saved_vae_checkpoint)
            if "sample_latent" in resume_checkpoint:
                fm_cfg.train_cfg.sample_latent = bool(
                    resume_checkpoint["sample_latent"]
                )
            if "fm_train_config" in resume_checkpoint:
                saved_normalization = resume_checkpoint["fm_train_config"].get(
                    "use_latent_normalization"
                )
                if (
                    args.use_latent_normalization is None
                    and saved_normalization is not None
                ):
                    fm_cfg.train_cfg.use_latent_normalization = bool(
                        saved_normalization
                    )
                elif (
                    args.use_latent_normalization is None
                    and saved_normalization is None
                    and "latent_mean" in resume_checkpoint
                    and "latent_std" in resume_checkpoint
                ):
                    # Checkpoints created before the coordinate-contract
                    # field was added used the presence of non-identity stats
                    # to signal the old normalized training convention.
                    saved_mean = resume_checkpoint["latent_mean"]
                    saved_std = resume_checkpoint["latent_std"]
                    fm_cfg.train_cfg.use_latent_normalization = not (
                        torch.allclose(saved_mean, torch.zeros_like(saved_mean))
                        and torch.allclose(saved_std, torch.ones_like(saved_std))
                    )
                saved_weight = resume_checkpoint["fm_train_config"].get(
                    "decoder_loss_weight"
                )
                if args.decoder_loss_weight is None and saved_weight is not None:
                    fm_cfg.train_cfg.decoder_loss_weight = float(saved_weight)
                saved_ema_decay = resume_checkpoint["fm_train_config"].get(
                    "ema_decay"
                )
                if args.ema_decay is None and saved_ema_decay is not None:
                    fm_cfg.train_cfg.ema_decay = float(saved_ema_decay)
                saved_null_prob = resume_checkpoint["fm_train_config"].get(
                    "null_label_prob"
                )
                if args.null_label_prob is None and saved_null_prob is not None:
                    fm_cfg.train_cfg.null_label_prob = float(saved_null_prob)
                saved_guidance = resume_checkpoint["fm_train_config"].get(
                    "guidance_scale"
                )
                if args.guidance_scale is None and saved_guidance is not None:
                    fm_cfg.train_cfg.guidance_scale = float(saved_guidance)
    train_flow_matching: TrainFlowMatching = TrainFlowMatching(fm_cfg=fm_cfg)

    if resume_path is not None:
        ckpt = torch.load(resume_path, weights_only=False)
        load_flow_state_dict(
            train_flow_matching.flow_net,
            ckpt["model"],
            source=str(resume_path),
        )
        if (
            train_flow_matching.ema_flow_net is not None
            and ckpt.get("ema_model") is not None
        ):
            load_flow_state_dict(
                train_flow_matching.ema_flow_net,
                ckpt["ema_model"],
                source=f"{resume_path} (ema_model)",
            )
            train_flow_matching.ema_steps = int(ckpt.get("ema_steps", 0))
        try:
            train_flow_matching.optimizer.load_state_dict(ckpt["optimizer"])
        except ValueError:
            # The CFG null embedding adds one parameter, so optimizer state
            # saved without it cannot be mapped exactly.  A fresh AdamW is the
            # intended behavior for a fine-tuning phase.
            logger.warning(
                "optimizer state has a different parameter count (CFG null "
                "embedding was added); starting a fresh optimizer"
            )
        if "scheduler" in ckpt:
            train_flow_matching.scheduler.load_state_dict(ckpt["scheduler"])
        else:
            # Older checkpoints did not save scheduler state. Fast-forward a
            # fresh one-shot cosine schedule to the resumed epoch.
            for _ in range(int(ckpt["next_epoch"])):
                train_flow_matching.scheduler.step()
        if (
            train_flow_matching.train_cfg.use_latent_normalization
            and "latent_mean" in ckpt
            and "latent_std" in ckpt
        ):
            train_flow_matching.latent_mean.copy_(
                ckpt["latent_mean"].to(train_flow_matching.latent_mean.device)
            )
            train_flow_matching.latent_std.copy_(
                ckpt["latent_std"].to(train_flow_matching.latent_std.device)
            )
        train_flow_matching.train_meta.next_epoch = ckpt["next_epoch"]
        train_flow_matching.train_meta.best_loss = ckpt["best_loss"]
        if args.reset_best_loss:
            # A fine-tuning phase changes the objective (label dropout), so
            # its loss scale is not comparable with the resumed best.
            train_flow_matching.train_meta.best_loss = float("inf")
            logger.info("best loss reset for the new training phase")

    # train
    train_flow_matching.train()
    train_flow_matching.train_model()


if __name__ == "__main__":
    main()
