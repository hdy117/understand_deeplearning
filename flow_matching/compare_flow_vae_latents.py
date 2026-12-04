"""Compare class-conditional Flow latents with VAE posterior samples.

This is a read-only experiment.  It keeps the Flow checkpoint's latent
normalization and sampling convention, then compares many generated airplane
latents with ``mean + delta * epsilon`` samples from the VAE encoder.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torchvision.io import read_image

from config import DEVICE, FMConfig, FlowMatchingModelConfig
from flow_matching import FlowMatching
from vae import VAE, load_vae_from_ckpt


def _load_airplane_paths(data_dir: Path) -> list[Path]:
    paths = sorted(path for path in (data_dir / "airplane").iterdir() if path.is_file())
    if not paths:
        raise FileNotFoundError(f"no airplane images found under {data_dir / 'airplane'}")
    return paths


@torch.inference_mode()
def _encode_images(
    vae: VAE,
    paths: list[Path],
    *,
    device: torch.device,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    means: list[torch.Tensor] = []
    sigmas: list[torch.Tensor] = []
    for start in range(0, len(paths), batch_size):
        images = torch.stack(
            [read_image(str(path)).float().div(255.0) for path in paths[start : start + batch_size]]
        ).to(device)
        mean, logvar = vae.encode(images)
        means.append(mean.flatten(start_dim=2).transpose(1, 2).float())
        sigmas.append(torch.exp(0.5 * logvar).flatten(start_dim=2).transpose(1, 2).float())
    return torch.cat(means, dim=0), torch.cat(sigmas, dim=0)


@torch.inference_mode()
def _sample_vae_latents(
    means: torch.Tensor,
    sigmas: torch.Tensor,
    count: int,
    *,
    delta: str,
    seed: int,
) -> torch.Tensor:
    generator = torch.Generator(device=means.device).manual_seed(seed)
    indices = torch.arange(count, device=means.device) % means.shape[0]
    # Shuffle image selection so repeated images do not form contiguous blocks.
    indices = indices[torch.randperm(count, generator=generator, device=means.device)]
    mean = means[indices]
    epsilon = torch.randn(mean.shape, device=mean.device, generator=generator)
    if delta == "sigma":
        scale = sigmas[indices]
    else:
        scale = torch.full_like(mean, float(delta))
    return mean + scale * epsilon


@torch.inference_mode()
def _sample_flow_latents(
    flow: FlowMatching,
    *,
    checkpoint: dict,
    class_index: int,
    count: int,
    batch_size: int,
    sampling_steps: int,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    model_cfg = FlowMatchingModelConfig(**checkpoint["fm_model_config"])
    latent_mean = checkpoint.get("latent_mean")
    latent_std = checkpoint.get("latent_std")
    if latent_mean is None or latent_std is None:
        latent_mean = torch.zeros(1, 1, model_cfg.latent_channels, device=device)
        latent_std = torch.ones_like(latent_mean)
    else:
        latent_mean = latent_mean.to(device)
        latent_std = latent_std.to(device)

    generator = torch.Generator(device=device).manual_seed(seed + class_index)
    labels = torch.zeros(batch_size, model_cfg.category_num, device=device)
    labels[:, class_index] = 1.0
    outputs: list[torch.Tensor] = []
    for start in range(0, count, batch_size):
        current = min(batch_size, count - start)
        current_labels = labels[:current]
        latent = torch.randn(
            current,
            model_cfg.num_tokens,
            model_cfg.latent_channels,
            device=device,
            generator=generator,
        )
        for step in range(sampling_steps):
            time = torch.full(
                (current, 1),
                step / sampling_steps,
                device=device,
            )
            latent = latent + flow(latent, time, current_labels) / sampling_steps
        outputs.append(latent * latent_std + latent_mean)
    return torch.cat(outputs, dim=0)


def _flat(latents: torch.Tensor) -> torch.Tensor:
    return latents.reshape(latents.shape[0], -1).float()


def _summary(flow: torch.Tensor, reference: torch.Tensor, *, seed: int) -> dict:
    """Distribution and sample-distance metrics in raw VAE latent coordinates."""
    flow_values = flow.reshape(-1, flow.shape[-1])
    ref_values = reference.reshape(-1, reference.shape[-1])
    flow_mean = flow_values.mean(dim=0)
    ref_mean = ref_values.mean(dim=0)
    flow_std = flow_values.std(dim=0, unbiased=False)
    ref_std = ref_values.std(dim=0, unbiased=False)
    token_mean_abs = (flow.mean(dim=0) - reference.mean(dim=0)).abs()
    token_std_ratio = (
        flow.std(dim=0, unbiased=False) / (reference.std(dim=0, unbiased=False) + 1e-6)
    )
    quantiles = torch.linspace(0.01, 0.99, 99, device=flow.device)
    flow_q = torch.quantile(flow_values, quantiles, dim=0)
    ref_q = torch.quantile(ref_values, quantiles, dim=0)

    generator = torch.Generator(device=flow.device).manual_seed(seed)
    shuffled = torch.randperm(reference.shape[0], generator=generator, device=flow.device)
    paired_rms = ((_flat(flow) - _flat(reference[shuffled])).square().mean(dim=1).sqrt()).mean()
    ref_pair_rms = ((_flat(reference) - _flat(reference[shuffled])).square().mean(dim=1).sqrt()).mean()

    subset = min(2000, flow.shape[0], reference.shape[0])
    flow_sub = _flat(flow[:subset])
    ref_sub = _flat(reference[:subset])
    nearest_values: list[torch.Tensor] = []
    block = 64
    for start in range(0, subset, block):
        distances = (
            flow_sub[start : start + block, None, :] - ref_sub[None, :, :]
        ).square().mean(dim=-1).sqrt()
        nearest_values.append(distances.min(dim=1).values)
    nearest_rms = torch.cat(nearest_values).mean()
    ref_nearest_values: list[torch.Tensor] = []
    for start in range(0, subset, block):
        distances = (
            ref_sub[start : start + block, None, :] - ref_sub[None, :, :]
        ).square().mean(dim=-1).sqrt()
        distances[:, start : start + block].fill_(float("inf"))
        ref_nearest_values.append(distances.min(dim=1).values)
    ref_nearest_rms = torch.cat(ref_nearest_values).mean()

    outside_3sigma = (
        ((flow_values < ref_values.mean(dim=0) - 3 * ref_values.std(dim=0, unbiased=False))
         | (flow_values > ref_values.mean(dim=0) + 3 * ref_values.std(dim=0, unbiased=False)))
        .float()
        .mean()
    )
    flow_flat = _flat(flow)
    ref_flat = _flat(reference)
    flow_centered = flow_flat - flow_flat.mean(dim=0, keepdim=True)
    ref_centered = ref_flat - ref_flat.mean(dim=0, keepdim=True)
    flow_cov = flow_centered.T @ flow_centered / max(flow_flat.shape[0] - 1, 1)
    ref_cov = ref_centered.T @ ref_centered / max(ref_flat.shape[0] - 1, 1)
    covariance_difference = flow_cov - ref_cov
    covariance_relative_frobenius = covariance_difference.norm() / ref_cov.norm().clamp_min(1e-8)
    flow_flat_std = flow_flat.std(dim=0, unbiased=False)
    ref_flat_std = ref_flat.std(dim=0, unbiased=False)
    flow_corr = flow_cov / (flow_flat_std[:, None] * flow_flat_std[None, :] + 1e-6)
    ref_corr = ref_cov / (ref_flat_std[:, None] * ref_flat_std[None, :] + 1e-6)
    mean_abs = (flow_mean - ref_mean).abs()
    std_abs = (flow_std - ref_std).abs()
    return {
        "flow_count": int(flow.shape[0]),
        "reference_count": int(reference.shape[0]),
        "mean_abs_mean_difference": float(mean_abs.mean()),
        "mean_rmse_difference": float((flow_mean - ref_mean).square().mean().sqrt()),
        "max_abs_mean_difference": float(mean_abs.max()),
        "mean_abs_std_difference": float(std_abs.mean()),
        "mean_std_ratio": float((flow_std / (ref_std + 1e-6)).mean()),
        "mean_abs_std_ratio_error": float((flow_std / (ref_std + 1e-6) - 1).abs().mean()),
        "quantile_wasserstein_mean": float((flow_q - ref_q).abs().mean()),
        "quantile_wasserstein_max": float((flow_q - ref_q).abs().max()),
        "outside_reference_3sigma": float(outside_3sigma),
        "covariance_relative_frobenius": float(covariance_relative_frobenius),
        "correlation_mean_abs_difference": float((flow_corr - ref_corr).abs().mean()),
        "random_paired_rms": float(paired_rms),
        "reference_random_pair_rms": float(ref_pair_rms),
        "nearest_reference_rms": float(nearest_rms),
        "reference_nearest_neighbor_rms": float(ref_nearest_rms),
        "nearest_over_reference_nn": float(nearest_rms / ref_nearest_rms.clamp_min(1e-8)),
        "flow_mean": flow_mean.cpu().tolist(),
        "reference_mean": ref_mean.cpu().tolist(),
        "flow_std": flow_std.cpu().tolist(),
        "reference_std": ref_std.cpu().tolist(),
        "per_token_channel_mean_abs_difference": token_mean_abs.cpu().tolist(),
        "per_token_channel_std_ratio": token_std_ratio.cpu().tolist(),
    }


@torch.inference_mode()
def _roundtrip_rmse(
    vae: VAE,
    latents: torch.Tensor,
    *,
    batch_size: int,
) -> float:
    errors: list[torch.Tensor] = []
    for start in range(0, len(latents), batch_size):
        chunk = latents[start : start + batch_size]
        encoded_mean, _ = vae.encode(vae.decode_tokens(chunk))
        encoded_tokens = encoded_mean.flatten(start_dim=2).transpose(1, 2)
        errors.append((encoded_tokens - chunk).square().mean(dim=(1, 2)))
    return float(torch.cat(errors).mean().sqrt())


def _write_report(path: Path, payload: dict) -> None:
    flow = payload["flow_checkpoint"]
    lines = [
        "# Airplane Flow latent vs VAE posterior latent",
        "",
        f"- Flow checkpoint: `{flow}`",
        f"- class: `{payload['class_name']}` (index {payload['class_index']})",
        f"- Flow samples: `{payload['flow_count']:,}`",
        f"- VAE source images: `{payload['vae_image_count']:,}` airplane test images",
        f"- VAE samples per reference: `{payload['vae_sample_count']:,}`",
        f"- device: `{payload['device']}`",
        "",
        "`delta=sigma` means the elementwise VAE posterior sample `mean + sigma * epsilon`; "
        "the scalar delta rows are controlled-noise references.",
        "",
        "## Results",
        "",
        "| VAE reference | mean abs mean diff | quantile W1 | std ratio | covariance rel. error | corr. MAE | outside 3σ | random pair RMS | nearest RMS | nearest / VAE-NN | Flow round-trip | VAE round-trip |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in payload["comparisons"].items():
        lines.append(
            f"| `{name}` | {metrics['mean_abs_mean_difference']:.5f} | "
            f"{metrics['quantile_wasserstein_mean']:.5f} | {metrics['mean_std_ratio']:.4f} | "
            f"{metrics['covariance_relative_frobenius']:.5f} | {metrics['correlation_mean_abs_difference']:.5f} | "
            f"{metrics['outside_reference_3sigma']:.5f} | {metrics['random_paired_rms']:.5f} | "
            f"{metrics['nearest_reference_rms']:.5f} | {metrics['nearest_over_reference_nn']:.3f} | "
            f"{payload['flow_roundtrip_rmse']:.5f} | {payload['roundtrip_rmse'][name]:.5f} |"
        )
    lines.extend(
        [
            "",
            "## Reading the distances",
            "",
            "`random pair RMS` compares unrelated Flow and VAE samples and is a scale reference. "
            "`nearest RMS` asks whether a generated Flow latent lands near any VAE reference latent. "
            "The denominator is the nearest-neighbor distance among VAE samples themselves; values near 1 "
            "mean the Flow samples are as close to the VAE cloud as its own sample density allows.",
            "",
            "`outside 3σ` is computed per latent scalar against the VAE reference marginal. "
            "It checks marginal tails, not the full joint distribution.",
            "",
            "## Per-channel summary for `delta=sigma`",
            "",
            "| channel | Flow mean | VAE mean | Flow std | VAE std | mean abs mean diff | std ratio |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    sigma = payload["comparisons"]["sigma"]
    for channel, (fm, vm, fs, vs, md, sr) in enumerate(
        zip(
            sigma["flow_mean"],
            sigma["reference_mean"],
            sigma["flow_std"],
            sigma["reference_std"],
            [sum(row[channel] for row in sigma["per_token_channel_mean_abs_difference"]) / len(sigma["per_token_channel_mean_abs_difference"]) for channel in range(len(sigma["flow_mean"]))],
            [sum(row[channel] for row in sigma["per_token_channel_std_ratio"]) / len(sigma["per_token_channel_std_ratio"]) for channel in range(len(sigma["flow_mean"]))],
        )
    ):
        lines.append(f"| {channel} | {fm:.5f} | {vm:.5f} | {fs:.5f} | {vs:.5f} | {md:.5f} | {sr:.4f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow-checkpoint", type=Path, required=True)
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--class-name", default="airplane")
    parser.add_argument("--class-index", type=int, default=0)
    parser.add_argument("--flow-count", type=int, default=20_000)
    parser.add_argument("--vae-sample-count", type=int, default=20_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20261124)
    parser.add_argument("--device", default=DEVICE)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.flow_count <= 0 or args.vae_sample_count <= 0 or args.batch_size <= 0:
        raise ValueError("counts and batch size must be positive")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)

    vae = load_vae_from_ckpt(str(args.vae_checkpoint))
    vae.to(device).eval()
    flow_checkpoint = torch.load(args.flow_checkpoint, map_location=device, weights_only=False)
    model_cfg = FlowMatchingModelConfig(**flow_checkpoint["fm_model_config"])
    flow = FlowMatching(model_config=model_cfg, device=device).eval()
    flow.load_state_dict(flow_checkpoint["model"])
    steps = args.steps or model_cfg.total_steps

    paths = _load_airplane_paths(args.data_dir)
    means, sigmas = _encode_images(
        vae,
        paths,
        device=device,
        batch_size=args.batch_size,
    )
    flow_latents = _sample_flow_latents(
        flow,
        checkpoint=flow_checkpoint,
        class_index=args.class_index,
        count=args.flow_count,
        batch_size=args.batch_size,
        sampling_steps=steps,
        seed=args.seed,
        device=device,
    )
    references = {
        "sigma": _sample_vae_latents(means, sigmas, args.vae_sample_count, delta="sigma", seed=args.seed + 1),
        "delta_0": _sample_vae_latents(means, sigmas, args.vae_sample_count, delta="0.0", seed=args.seed + 2),
        "delta_0.25": _sample_vae_latents(means, sigmas, args.vae_sample_count, delta="0.25", seed=args.seed + 3),
        "delta_0.50": _sample_vae_latents(means, sigmas, args.vae_sample_count, delta="0.5", seed=args.seed + 4),
        "delta_1.00": _sample_vae_latents(means, sigmas, args.vae_sample_count, delta="1.0", seed=args.seed + 5),
    }

    comparisons = {name: _summary(flow_latents, reference, seed=args.seed + 100 + index) for index, (name, reference) in enumerate(references.items())}
    flow_roundtrip = _roundtrip_rmse(vae, flow_latents, batch_size=args.batch_size)
    roundtrip = {name: _roundtrip_rmse(vae, reference, batch_size=args.batch_size) for name, reference in references.items()}
    payload = {
        "flow_checkpoint": str(args.flow_checkpoint),
        "vae_checkpoint": str(args.vae_checkpoint),
        "class_name": args.class_name,
        "class_index": args.class_index,
        "flow_count": args.flow_count,
        "vae_sample_count": args.vae_sample_count,
        "vae_image_count": len(paths),
        "sampling_steps": steps,
        "device": str(device),
        "flow_best_loss": flow_checkpoint.get("best_loss"),
        "sample_latent": bool(flow_checkpoint.get("sample_latent", False)),
        "comparisons": comparisons,
        "flow_roundtrip_rmse": flow_roundtrip,
        "roundtrip_rmse": roundtrip,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_report(args.output_dir / "report.md", payload)
    print(json.dumps({name: {key: value for key, value in metrics.items() if key.endswith("rms") or key in {"mean_abs_mean_difference", "quantile_wasserstein_mean", "mean_std_ratio", "covariance_relative_frobenius", "correlation_mean_abs_difference", "outside_reference_3sigma"}} for name, metrics in comparisons.items()}, indent=2))
    print(f"saved: {args.output_dir / 'metrics.json'}")
    print(f"saved: {args.output_dir / 'report.md'}")


if __name__ == "__main__":
    main()
