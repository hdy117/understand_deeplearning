"""Train the Flow Matching model on a tiny stratified subset.

This is a diagnostic, not a production training entry point.  It isolates
whether the current architecture and objective can fit a small number of
images before attributing poor full-dataset results to generalization.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torchvision.io import read_image

from config import LATENT_CHANNELS, FlowMatchingModelConfig
from dataset import ImgDataset
from config import DataConfig
from flow_matching import FlowMatching
from vae import VAE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=10)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-steps", type=int, default=100)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        default=Path(
            "outputs_vae_latent16_ds4_kl1e4_ssim01_lpips01_bs512_e200/"
            "vae_best.pt"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def stratified_paths(
    dataset: ImgDataset,
    per_class: int,
) -> tuple[list[str], list[Path]]:
    """Choose evenly spaced examples from every class."""
    by_class: dict[str, list[Path]] = {}
    for category, filename in zip(
        dataset.data_holder.category,
        dataset.data_holder.path,
        strict=True,
    ):
        by_class.setdefault(category, []).append(Path(filename))

    categories = sorted(by_class)
    selected_categories: list[str] = []
    selected_paths: list[Path] = []
    for category in categories:
        paths = sorted(by_class[category])
        if len(paths) < per_class:
            raise ValueError(
                f"{category} has {len(paths)} images, fewer than {per_class}"
            )
        indices = torch.linspace(
            0,
            len(paths) - 1,
            per_class,
        ).round().long()
        for index in indices.tolist():
            selected_categories.append(category)
            selected_paths.append(paths[index])
    return selected_categories, selected_paths


@torch.inference_mode()
def encode_subset(
    vae: VAE,
    paths: list[Path],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = torch.stack(
        [read_image(str(path)).float().div(255.0) for path in paths]
    ).to(device)
    image_mean, image_logvar = vae.encode(images)
    latent_mean = image_mean.flatten(start_dim=2).transpose(1, 2).contiguous()
    latent_std = (
        torch.exp(0.5 * image_logvar)
        .flatten(start_dim=2)
        .transpose(1, 2)
        .contiguous()
    )
    return images, latent_mean, latent_std


def format_grid(images: torch.Tensor, classes: int, per_class: int) -> torch.Tensor:
    """Return examples ordered as one category per row when possible."""
    return torch.cat(
        [
            images[index * per_class : (index + 1) * per_class]
            for index in range(classes)
        ],
        dim=0,
    )


@torch.inference_mode()
def sample_flow(
    flow: FlowMatching,
    *,
    classes: int,
    samples_per_class: int,
    sampling_steps: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(seed)
    labels = torch.eye(classes, device=device).repeat_interleave(
        samples_per_class,
        dim=0,
    )
    latent = torch.randn(
        classes * samples_per_class,
        flow.num_tokens,
        flow.latent_channels,
        device=device,
        generator=generator,
    )
    for step in range(sampling_steps):
        time = torch.full(
            (len(latent), 1),
            step / sampling_steps,
            device=device,
        )
        latent = latent + flow(latent, time, labels) / sampling_steps
    return latent


def main() -> int:
    args = parse_args()
    if args.per_class <= 0 or args.steps <= 0:
        raise ValueError("per-class and steps must be positive")
    if args.samples_per_class <= 0 or args.batch_size <= 0:
        raise ValueError("samples-per-class and batch-size must be positive")
    if args.sampling_steps <= 0:
        raise ValueError("sampling-steps must be positive")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = ImgDataset(DataConfig().train_dir, DataConfig())
    categories, paths = stratified_paths(dataset, args.per_class)
    class_names = sorted(set(categories))
    class_to_index = {name: index for index, name in enumerate(class_names)}
    class_indices = torch.tensor(
        [class_to_index[name] for name in categories],
        dtype=torch.long,
        device=device,
    )

    vae = VAE.from_checkpoint(str(args.vae_checkpoint), map_location=device)
    vae = vae.to(device).eval()
    images, latent_mean, latent_std = encode_subset(
        vae,
        paths,
        device=device,
    )
    labels = F.one_hot(class_indices, num_classes=len(class_names)).float()

    model_config = FlowMatchingModelConfig(
        d_model=64,
        latent_channels=LATENT_CHANNELS,
        num_tokens=64,
        n_layer=8,
        n_head=4,
        conditioning="ada_ln_zero",
        position_embedding="2d",
        input_adapter="conv_concat",
        output_adapter="conv2d",
        total_steps=args.sampling_steps,
        sampling_seed=args.seed,
        category_num=len(class_names),
    )
    flow = FlowMatching(model_config, device=device)
    optimizer = torch.optim.AdamW(flow.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.steps,
        eta_min=args.lr * 0.05,
    )

    subset_size = len(paths)
    effective_batch = min(args.batch_size, subset_size)
    losses: list[float] = []
    flow.train()
    for step in range(args.steps):
        indices = torch.randperm(subset_size, device=device)[:effective_batch]
        mu = latent_mean[indices]
        sampled_target = mu + latent_std[indices] * torch.randn_like(mu)
        source = torch.randn_like(sampled_target)
        time = torch.rand((effective_batch, 1), device=device)
        interpolated, target_velocity = flow.get_xt_and_xt_dot(
            x0=source,
            x1=sampled_target,
            T=time,
        )
        predicted_velocity = flow(
            interpolated,
            time,
            labels[indices],
        )
        loss = F.mse_loss(predicted_velocity.float(), target_velocity.float())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        losses.append(loss.item())

        if step == 0 or (step + 1) % max(1, args.steps // 10) == 0:
            print(
                f"step {step + 1}/{args.steps}: "
                f"velocity_mse={sum(losses[-100:]) / len(losses[-100:]):.6f}"
            )

    flow.eval()
    generated = sample_flow(
        flow,
        classes=len(class_names),
        samples_per_class=args.samples_per_class,
        sampling_steps=args.sampling_steps,
        device=device,
        seed=args.seed + 1,
    )
    with torch.inference_mode():
        generated_images = vae.decode_tokens(generated)
    source_grid = format_grid(images.cpu(), len(class_names), args.per_class)
    generated_grid = format_grid(
        generated_images.cpu(),
        len(class_names),
        args.samples_per_class,
    )
    grid_columns = max(10, args.per_class)
    torchvision.utils.save_image(
        source_grid,
        args.output_dir / "training_subset.png",
        nrow=grid_columns,
        padding=2,
    )
    torchvision.utils.save_image(
        generated_grid,
        args.output_dir / "generated_samples.png",
        nrow=grid_columns,
        padding=2,
    )

    nearest_latent_rmse: list[float] = []
    nearest_pixel_mse: list[float] = []
    for class_index in range(len(class_names)):
        generated_class = generated[
            class_index * args.samples_per_class : (class_index + 1)
            * args.samples_per_class
        ].reshape(args.samples_per_class, -1)
        target_class = latent_mean[
            class_index * args.per_class : (class_index + 1) * args.per_class
        ].reshape(args.per_class, -1)
        latent_distances = (
            generated_class[:, None, :] - target_class[None, :, :]
        ).square().mean(dim=-1).sqrt()
        nearest_latent_rmse.append(float(latent_distances.min(dim=1).values.mean()))

        generated_class_images = generated_images[
            class_index * args.samples_per_class : (class_index + 1)
            * args.samples_per_class
        ].float()
        target_class_images = images[
            class_index * args.per_class : (class_index + 1) * args.per_class
        ].float()
        pixel_distances = (
            generated_class_images[:, None]
            - target_class_images[None]
        ).square().flatten(2).mean(dim=-1)
        nearest_pixel_mse.append(float(pixel_distances.min(dim=1).values.mean()))

    recent_window = min(200, len(losses))
    payload = {
        "per_class": args.per_class,
        "subset_size": subset_size,
        "steps": args.steps,
        "batch_size": effective_batch,
        "initial_loss": losses[0],
        "final_window_velocity_mse": sum(losses[-recent_window:])
        / recent_window,
        "minimum_window_velocity_mse": min(
            sum(losses[max(0, start - recent_window) : start]) / recent_window
            for start in range(recent_window, len(losses) + 1)
        ),
        "nearest_training_latent_rmse_mean": sum(nearest_latent_rmse)
        / len(nearest_latent_rmse),
        "nearest_training_image_mse_mean": sum(nearest_pixel_mse)
        / len(nearest_pixel_mse),
        "nearest_training_latent_rmse_by_class": nearest_latent_rmse,
        "nearest_training_image_mse_by_class": nearest_pixel_mse,
        "model_parameters": sum(parameter.numel() for parameter in flow.parameters()),
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    torch.save(
        {
            "model": flow.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "model_config": model_config,
            "metrics": payload,
            "sampled_paths": paths,
        },
        args.output_dir / "overfit_checkpoint.pt",
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
