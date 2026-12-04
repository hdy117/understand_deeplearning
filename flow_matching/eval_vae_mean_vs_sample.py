"""Evaluate deterministic and posterior-sample VAE reconstructions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import DataConfig
from dataset import ImgDataset
from vae import LPIPSLoss, load_vae_from_ckpt, structural_similarity


def metrics(reconstruction: torch.Tensor, target: torch.Tensor, lpips: LPIPSLoss) -> dict[str, float]:
    error = reconstruction.float() - target.float()
    per_sample_mse = error.square().flatten(start_dim=1).mean(dim=1)
    return {
        "mse": per_sample_mse.mean().item(),
        "mae": error.abs().flatten(start_dim=1).mean(dim=1).mean().item(),
        "psnr": (-10.0 * torch.log10(per_sample_mse.clamp_min(1e-12))).mean().item(),
        "ssim": structural_similarity(reconstruction, target).item(),
        "lpips": lpips(reconstruction, target).item(),
    }


@torch.inference_mode()
def evaluate(
    checkpoint: Path,
    *,
    batch_size: int,
    seed: int,
    data_dir: Path | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_vae_from_ckpt(str(checkpoint)).to(device).eval()
    data_config = DataConfig(data_dir=str(data_dir)) if data_dir else DataConfig()
    dataset = ImgDataset(data_config.test_dir, data_config)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4,
                        pin_memory=device.type == "cuda", persistent_workers=True)
    lpips = LPIPSLoss(device=device).eval()
    generator = torch.Generator(device=device).manual_seed(seed)
    sum_mu = torch.zeros(model.latent_channels, device=device)
    sum_mu_sq = torch.zeros_like(sum_mu)
    sum_sigma = torch.zeros_like(sum_mu)
    sum_sigma_sq = torch.zeros_like(sum_mu)
    sum_kl = 0.0
    count = 0
    mean_values: list[tuple[dict[str, float], int]] = []
    sample_values: list[tuple[dict[str, float], int]] = []
    sample_delta_sum = 0.0
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        mean, logvar = model.encode(images)
        sigma = torch.exp(0.5 * logvar)
        epsilon = torch.randn(mean.shape, generator=generator, device=device)
        sample = mean + sigma * epsilon
        mean_recon = model.decode(mean)
        sample_recon = model.decode(sample)
        batch_count = images.shape[0]
        mean_values.append((metrics(mean_recon, images, lpips), batch_count))
        sample_values.append((metrics(sample_recon, images, lpips), batch_count))
        sample_delta_sum += (sample_recon.float() - mean_recon.float()).square().mean().item() * batch_count
        flat_mu = mean.float().permute(1, 0, 2, 3).reshape(model.latent_channels, -1)
        flat_sigma = sigma.float().permute(1, 0, 2, 3).reshape(model.latent_channels, -1)
        sum_mu += flat_mu.sum(dim=1)
        sum_mu_sq += flat_mu.square().sum(dim=1)
        sum_sigma += flat_sigma.sum(dim=1)
        sum_sigma_sq += flat_sigma.square().sum(dim=1)
        sum_kl += (-0.5 * (1.0 + logvar - mean.square() - logvar.exp()).sum()).item()
        count += flat_mu.shape[1]

    def average(values: list[tuple[dict[str, float], int]]) -> dict[str, float]:
        total = sum(weight for _, weight in values)
        return {key: sum(item[key] * weight for item, weight in values) / total for key in values[0][0]}

    mu_mean = sum_mu / count
    mu_std = (sum_mu_sq / count - mu_mean.square()).clamp_min(0).sqrt()
    sigma_mean = sum_sigma / count
    sigma_std = (sum_sigma_sq / count - sigma_mean.square()).clamp_min(0).sqrt()
    sigma_rms = (sigma_mean.square() + sigma_std.square()).sqrt()
    snr = mu_std.square() / sigma_rms.square().clamp_min(1e-12)
    return {
        "checkpoint": str(checkpoint),
        "latent_shape": [model.latent_channels, model.latent_size, model.latent_size],
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "test_images": len(dataset),
        "mean_reconstruction": average(mean_values),
        "posterior_sample_reconstruction": average(sample_values),
        "sample_minus_mean_reconstruction_mse": sample_delta_sum / len(dataset),
        "posterior": {
            "mu_mean": mu_mean.cpu().tolist(),
            "mu_std": mu_std.cpu().tolist(),
            "sigma_mean": sigma_mean.cpu().tolist(),
            "sigma_std": sigma_std.cpu().tolist(),
            "sigma_rms": sigma_rms.cpu().tolist(),
            "signal_to_noise": snr.cpu().tolist(),
            "mean_kl_per_image": sum_kl / len(dataset),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()
    payload = [
        evaluate(
            path,
            batch_size=args.batch_size,
            seed=1234,
            data_dir=args.data_dir,
        )
        for path in args.checkpoint
    ]
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
