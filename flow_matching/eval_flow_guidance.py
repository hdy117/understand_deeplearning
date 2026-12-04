"""Evaluate classifier-free guidance for a trained Flow Matching checkpoint.

The script generates latents from one fixed noise tensor at a sweep of guidance
scales ``w`` (the same source samples for every scale, so differences come from
guidance alone), decodes them with the frozen VAE, and reports:

- latent Frechet distance to real VAE posterior samples (global and per class)
- per-channel marginal statistics and VAE round-trip error
- between-class separation relative to within-class spread, in latent and
  image space
- one image grid per guidance scale

Usage:

    python eval_flow_guidance.py \
        --checkpoint outputs_.../flow_matching_best.pt \
        --guidance-scales 0 1 1.5 2 3 4 \
        --samples-per-class 1000
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader

from config import DEVICE, DataConfig, FlowMatchingModelConfig
from dataset import ImgDataset
from flow_matching import FlowMatching, load_flow_state_dict
from vae import VAE, load_vae_from_ckpt

CATEGORY_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--state-key",
        default="model",
        choices=("model", "ema_model"),
        help="which weight set to evaluate",
    )
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        default=None,
        help="defaults to the path recorded in the Flow checkpoint",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="directory containing train/ and test/",
    )
    parser.add_argument(
        "--guidance-scales",
        type=float,
        nargs="+",
        default=[0.0, 1.0, 1.5, 2.0, 3.0, 4.0],
    )
    parser.add_argument("--samples-per-class", type=int, default=1000)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="defaults to the checkpoint's directory",
    )
    return parser.parse_args()


def _resolve_data_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    project_root = Path(__file__).parent
    for candidate in ("data_rw", "data"):
        if (project_root / candidate).exists():
            return project_root / candidate
    raise FileNotFoundError("no data directory found")


def _load_flow(
    checkpoint_path: Path,
    state_key: str,
    device: torch.device,
) -> tuple[FlowMatching, dict, torch.Tensor, torch.Tensor]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = FlowMatchingModelConfig(**checkpoint["fm_model_config"])
    flow = FlowMatching(model_config=model_cfg, device=device)
    if checkpoint.get(state_key) is None:
        raise ValueError(f"checkpoint has no '{state_key}' weights")
    load_flow_state_dict(flow, checkpoint[state_key], source=str(checkpoint_path))
    flow.eval()
    for parameter in flow.parameters():
        parameter.requires_grad_(False)

    latent_mean = checkpoint.get("latent_mean")
    latent_std = checkpoint.get("latent_std")
    if latent_mean is None or latent_std is None:
        latent_mean = torch.zeros(1, 1, model_cfg.latent_channels)
        latent_std = torch.ones_like(latent_mean)
    return (
        flow,
        checkpoint,
        latent_mean.to(device).float(),
        latent_std.to(device).float(),
    )


@torch.inference_mode()
def _reference_latents(
    vae: VAE,
    loader: DataLoader,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode the test split into posterior-sample latent tokens."""
    torch.manual_seed(seed)
    latents: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    for images, label_batch in loader:
        images = images.to(device, non_blocking=True)
        latents.append(vae.encode_tokens(images, sample_latent=True).float())
        labels.append(label_batch.to(device))
    return torch.cat(latents), torch.cat(labels)


@torch.inference_mode()
def _sample_flow_latents(
    flow: FlowMatching,
    labels: torch.Tensor,
    noise: torch.Tensor,
    *,
    guidance_scale: float,
    sampling_steps: int,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    one_step = 1.0 / sampling_steps
    outputs: list[torch.Tensor] = []
    for start in range(0, noise.shape[0], batch_size):
        latent = noise[start : start + batch_size].clone()
        current_labels = labels[start : start + batch_size]
        for step in range(sampling_steps):
            time = torch.full(
                (latent.shape[0], 1),
                step * one_step,
                device=device,
            )
            velocity = flow.forward_with_guidance(
                latent,
                time,
                current_labels,
                guidance_scale,
            )
            latent = latent + one_step * velocity
        outputs.append(latent)
    return torch.cat(outputs)


def _gaussian_stats(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and covariance of ``[N, D]`` float64 samples."""
    mean = values.mean(dim=0)
    centered = values - mean
    covariance = centered.T @ centered / max(values.shape[0] - 1, 1)
    return mean, covariance


def _frechet(
    mean_a: torch.Tensor,
    covariance_a: torch.Tensor,
    mean_b: torch.Tensor,
    covariance_b: torch.Tensor,
) -> float:
    """Frechet distance between two Gaussians."""
    difference = mean_a - mean_b
    values_a, vectors_a = torch.linalg.eigh(covariance_a)
    sqrt_a = (vectors_a * values_a.clamp_min(0).sqrt()) @ vectors_a.T
    middle = sqrt_a @ covariance_b @ sqrt_a
    middle = (middle + middle.T) / 2
    trace_term = torch.linalg.eigvalsh(middle).clamp_min(0).sqrt().sum()
    distance = (
        difference @ difference
        + torch.trace(covariance_a)
        + torch.trace(covariance_b)
        - 2.0 * trace_term
    )
    return float(distance)


def _sample_mean_pairwise(x: torch.Tensor, pairs: int, seed: int) -> float:
    """Mean RMS distance over random pairs of rows in ``x``.

    The generator is re-seeded per call so every guidance scale draws the same
    pairs and the comparison is not polluted by pair sampling noise.
    """
    n = x.shape[0]
    if n < 2:
        return float("nan")
    generator = torch.Generator(device=x.device).manual_seed(seed)
    index_a = torch.randint(0, n, (pairs,), generator=generator, device=x.device)
    index_b = torch.randint(0, n, (pairs,), generator=generator, device=x.device)
    keep = index_a != index_b
    index_a, index_b = index_a[keep], index_b[keep]
    distance = (x[index_a] - x[index_b]).square().mean(dim=1).sqrt()
    return float(distance.mean())


@torch.inference_mode()
def _roundtrip_rmse(vae: VAE, latents: torch.Tensor, batch_size: int) -> float:
    errors: list[torch.Tensor] = []
    for start in range(0, latents.shape[0], batch_size):
        chunk = latents[start : start + batch_size]
        encoded_mean, _ = vae.encode(vae.decode_tokens(chunk))
        encoded = encoded_mean.flatten(start_dim=2).transpose(1, 2)
        errors.append((encoded - chunk).square().mean(dim=(1, 2)))
    return float(torch.cat(errors).mean().sqrt())


def _latent_class_geometry(
    latents: torch.Tensor,
    labels: torch.Tensor,
    class_count: int,
    pairs: int,
    seed: int,
) -> dict:
    """Between-class centroid distance divided by within-class spread."""
    flat = latents.reshape(latents.shape[0], -1).float()
    class_ids = labels.argmax(dim=1)
    centroids = []
    intra = []
    for class_index in range(class_count):
        member = flat[class_ids == class_index]
        if member.shape[0] == 0:
            continue
        centroids.append(member.mean(dim=0))
        intra.append(_sample_mean_pairwise(member, pairs, seed))
    centroids = torch.stack(centroids)
    inter = _sample_mean_pairwise(centroids, class_count * class_count, seed + 1)
    intra_mean = sum(intra) / len(intra)
    return {
        "inter_class_centroid_rms": inter,
        "intra_class_rms": intra_mean,
        "inter_over_intra": inter / max(intra_mean, 1e-8),
    }


def _image_class_geometry(
    images: torch.Tensor,
    labels: torch.Tensor,
    class_count: int,
    pairs: int,
    seed: int,
) -> dict:
    flat = images.reshape(images.shape[0], -1).float()
    class_ids = labels.argmax(dim=1)
    centroids = []
    intra = []
    for class_index in range(class_count):
        member = flat[class_ids == class_index]
        if member.shape[0] == 0:
            continue
        centroids.append(member.mean(dim=0))
        intra.append(_sample_mean_pairwise(member, pairs, seed))
    centroids = torch.stack(centroids)
    inter = _sample_mean_pairwise(centroids, class_count * class_count, seed + 1)
    intra_mean = sum(intra) / len(intra)
    return {
        "inter_class_centroid_rms": inter,
        "intra_class_rms": intra_mean,
        "inter_over_intra": inter / max(intra_mean, 1e-8),
    }


def _marginal_stats(
    generated: torch.Tensor,
    reference: torch.Tensor,
) -> dict:
    gen_values = generated.reshape(-1, generated.shape[-1]).float()
    ref_values = reference.reshape(-1, reference.shape[-1]).float()
    ref_mean = ref_values.mean(dim=0)
    ref_std = ref_values.std(dim=0, unbiased=False)
    gen_mean = gen_values.mean(dim=0)
    gen_std = gen_values.std(dim=0, unbiased=False)
    outside = (
        (gen_values < ref_mean - 3 * ref_std) | (gen_values > ref_mean + 3 * ref_std)
    ).float().mean()
    return {
        "per_channel_std_ratio": (gen_std / (ref_std + 1e-8)).tolist(),
        "mean_std_ratio": float((gen_std / (ref_std + 1e-8)).mean()),
        "per_channel_mean_abs_error": (gen_mean - ref_mean).abs().tolist(),
        "outside_reference_3sigma": float(outside),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(DEVICE)
    output_dir = args.output_dir or args.checkpoint.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    flow, checkpoint, latent_mean, latent_std = _load_flow(
        args.checkpoint, args.state_key, device
    )
    model_cfg = FlowMatchingModelConfig(**checkpoint["fm_model_config"])
    vae_checkpoint = args.vae_checkpoint or Path(checkpoint["vae_checkpoint"])
    vae = load_vae_from_ckpt(str(vae_checkpoint))
    if vae is None:
        raise ValueError(f"failed to load VAE from {vae_checkpoint}")
    vae = vae.to(device).eval()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    data_dir = _resolve_data_dir(args.data_dir)
    data_cfg = DataConfig(data_dir=str(data_dir))
    test_dataset = ImgDataset(data_dir=data_cfg.test_dir, data_config=data_cfg)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    reference, reference_labels = _reference_latents(
        vae, test_loader, device, args.seed
    )
    class_count = model_cfg.category_num
    token_count = model_cfg.num_tokens
    channel_count = model_cfg.latent_channels
    per_class = args.samples_per_class

    # One source tensor shared by every guidance scale.
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    noise = torch.randn(
        per_class * class_count,
        token_count,
        channel_count,
        device=device,
        generator=generator,
    )
    sample_labels = (
        torch.eye(class_count, device=device)
        .repeat_interleave(per_class, dim=0)
    )

    # Raw-coordinate reference for marginal statistics and round-trip.
    reference_raw = reference * latent_std + latent_mean
    ref_flat = reference.reshape(-1, token_count * channel_count)
    ref_mean, ref_cov = _gaussian_stats(ref_flat.double())

    geometry_seed = args.seed + 2
    results: dict[str, dict] = {}
    for scale in args.guidance_scales:
        latents = _sample_flow_latents(
            flow,
            sample_labels,
            noise,
            guidance_scale=scale,
            sampling_steps=args.sampling_steps,
            batch_size=args.batch_size,
            device=device,
        )
        raw = latents * latent_std + latent_mean
        images = vae.decode_tokens(raw).clamp(0.0, 1.0)

        gen_flat = raw.reshape(-1, token_count * channel_count)
        gen_mean, gen_cov = _gaussian_stats(gen_flat.double())
        frechet_global = _frechet(ref_mean, ref_cov, gen_mean, gen_cov)

        frechet_per_class = []
        for class_index in range(class_count):
            class_mask_ref = reference_labels.argmax(dim=1) == class_index
            class_mask_gen = sample_labels.argmax(dim=1) == class_index
            ref_c = reference_raw[class_mask_ref].reshape(
                -1, token_count * channel_count
            )
            gen_c = raw[class_mask_gen].reshape(-1, token_count * channel_count)
            mu_ref, cov_ref = _gaussian_stats(ref_c.double())
            mu_gen, cov_gen = _gaussian_stats(gen_c.double())
            frechet_per_class.append(_frechet(mu_ref, cov_ref, mu_gen, cov_gen))

        metrics = {
            "guidance_scale": scale,
            "latent_frechet_global": frechet_global,
            "latent_frechet_per_class": frechet_per_class,
            "latent_frechet_per_class_mean": sum(frechet_per_class) / class_count,
            **_marginal_stats(raw, reference_raw),
            "generated_roundtrip_rmse": _roundtrip_rmse(vae, raw, args.batch_size),
            "latent_geometry": _latent_class_geometry(
                raw, sample_labels, class_count, 4000, geometry_seed
            ),
            "image_geometry": _image_class_geometry(
                images, sample_labels, class_count, 2000, geometry_seed
            ),
        }
        results[f"{scale:g}"] = metrics
        print(
            f"w={scale:g}  latentFID={frechet_global:.4f}  "
            f"per-class={metrics['latent_frechet_per_class_mean']:.4f}  "
            f"std_ratio={metrics['mean_std_ratio']:.4f}  "
            f"inter/intra(lat)={metrics['latent_geometry']['inter_over_intra']:.4f}  "
            f"inter/intra(img)={metrics['image_geometry']['inter_over_intra']:.4f}",
            flush=True,
        )

        grid_count = 10
        grid_index = torch.cat(
            [
                torch.arange(c * per_class, c * per_class + grid_count)
                for c in range(class_count)
            ]
        )
        grid_path = output_dir / f"guidance_grid_w{scale:g}.png"
        grid_path.parent.mkdir(parents=True, exist_ok=True)
        torchvision.utils.save_image(
            images[grid_index],
            grid_path,
            nrow=grid_count,
        )
        print(f"saved {grid_path}", flush=True)

    payload = {
        "flow_checkpoint": str(args.checkpoint),
        "state_key": args.state_key,
        "vae_checkpoint": str(vae_checkpoint),
        "samples_per_class": per_class,
        "sampling_steps": args.sampling_steps,
        "seed": args.seed,
        "reference_count": int(reference.shape[0]),
        "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "guidance_sweep.json"
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"saved {json_path}", flush=True)

    lines = [
        "# Classifier-free guidance sweep",
        "",
        f"- Flow checkpoint: `{args.checkpoint}` ({args.state_key})",
        f"- VAE checkpoint: `{vae_checkpoint}`",
        f"- Generated latents: {per_class} per class, {args.sampling_steps}-step Euler",
        f"- Reference: {reference.shape[0]:,} test posterior samples",
        "",
        "| w | latent FID (global) | latent FID (per-class mean) | std ratio | outside 3σ | round-trip | inter/intra latent | inter/intra image |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, metrics in results.items():
        lines.append(
            f"| {key} | {metrics['latent_frechet_global']:.4f} | "
            f"{metrics['latent_frechet_per_class_mean']:.4f} | "
            f"{metrics['mean_std_ratio']:.4f} | "
            f"{metrics['outside_reference_3sigma']:.5f} | "
            f"{metrics['generated_roundtrip_rmse']:.5f} | "
            f"{metrics['latent_geometry']['inter_over_intra']:.4f} | "
            f"{metrics['image_geometry']['inter_over_intra']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Lower latent FID is closer to the real posterior distribution.",
            "`inter/intra` compares between-class centroid distance with the",
            "within-class spread; guidance is expected to raise it.",
        ]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    markdown_path = output_dir / "guidance_sweep.md"
    markdown_path.write_text("\n".join(lines) + "\n")
    print(f"saved {markdown_path}", flush=True)


if __name__ == "__main__":
    main()
