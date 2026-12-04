"""Compare latent feature statistics from two VAE checkpoints."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import DataConfig
from dataset import ImgDataset
from vae import load_vae_from_ckpt


def _empty_stats(channels: int, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "sum_a": torch.zeros(channels, device=device),
        "sum_b": torch.zeros(channels, device=device),
        "sum_a2": torch.zeros(channels, device=device),
        "sum_b2": torch.zeros(channels, device=device),
        "sum_ab": torch.zeros((channels, channels), device=device),
        "sum_abs_diff": torch.zeros(channels, device=device),
        "sum_sq_diff": torch.zeros(channels, device=device),
        "sum_abs_sample_diff": torch.zeros(channels, device=device),
        "sum_sq_sample_diff": torch.zeros(channels, device=device),
        "count": torch.zeros((), device=device),
    }


def _update(
    stats: dict[str, torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    sample_a: torch.Tensor,
    sample_b: torch.Tensor,
) -> None:
    # Inputs are [B,C,H,W]; flatten image and spatial dimensions together.
    a = a.float().permute(1, 0, 2, 3).reshape(a.shape[1], -1)
    b = b.float().permute(1, 0, 2, 3).reshape(b.shape[1], -1)
    sample_a = sample_a.float().permute(1, 0, 2, 3).reshape(a.shape[0], -1)
    sample_b = sample_b.float().permute(1, 0, 2, 3).reshape(b.shape[0], -1)
    stats["sum_a"] += a.sum(dim=1)
    stats["sum_b"] += b.sum(dim=1)
    stats["sum_a2"] += a.square().sum(dim=1)
    stats["sum_b2"] += b.square().sum(dim=1)
    stats["sum_ab"] += a @ b.T
    direct_diff = a - b
    sample_diff = sample_a - sample_b
    stats["sum_abs_diff"] += direct_diff.abs().sum(dim=1)
    stats["sum_sq_diff"] += direct_diff.square().sum(dim=1)
    stats["sum_abs_sample_diff"] += sample_diff.abs().sum(dim=1)
    stats["sum_sq_sample_diff"] += sample_diff.square().sum(dim=1)
    stats["count"] += a.shape[1]


def _finalize(stats: dict[str, torch.Tensor]) -> dict:
    count = stats["count"]
    mean_a = stats["sum_a"] / count
    mean_b = stats["sum_b"] / count
    var_a = (stats["sum_a2"] / count - mean_a.square()).clamp_min(0.0)
    var_b = (stats["sum_b2"] / count - mean_b.square()).clamp_min(0.0)
    cov = stats["sum_ab"] / count - mean_a[:, None] * mean_b[None, :]
    corr = cov / (var_a.sqrt()[:, None] * var_b.sqrt()[None, :]).clamp_min(1e-12)
    abs_corr = corr.abs()
    channels = corr.shape[0]
    permutations = list(itertools.permutations(range(channels)))
    best = max(permutations, key=lambda p: sum(abs_corr[i, p[i]].item() for i in range(channels)))
    matched = torch.tensor([abs_corr[i, best[i]] for i in range(channels)])
    return {
        "count": int(count.item()),
        "mu_mean_a": mean_a.cpu().tolist(),
        "mu_mean_b": mean_b.cpu().tolist(),
        "mu_std_a": var_a.sqrt().cpu().tolist(),
        "mu_std_b": var_b.sqrt().cpu().tolist(),
        "mu_direct_mae_per_channel": (stats["sum_abs_diff"] / count).cpu().tolist(),
        "mu_direct_rmse_per_channel": (stats["sum_sq_diff"] / count).sqrt().cpu().tolist(),
        "sample_direct_mae_per_channel": (stats["sum_abs_sample_diff"] / count).cpu().tolist(),
        "sample_direct_rmse_per_channel": (stats["sum_sq_sample_diff"] / count).sqrt().cpu().tolist(),
        "correlation": corr.cpu().tolist(),
        "absolute_correlation": abs_corr.cpu().tolist(),
        "best_abs_correlation_matching_b_to_a": list(best),
        "best_abs_correlation_per_channel": matched.tolist(),
        "best_abs_correlation_mean": matched.mean().item(),
    }


@torch.inference_mode()
def compare(mse_checkpoint: Path, mae_checkpoint: Path, batch_size: int) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mse = load_vae_from_ckpt(str(mse_checkpoint)).to(device).eval()
    mae = load_vae_from_ckpt(str(mae_checkpoint)).to(device).eval()
    if (mse.latent_channels, mse.latent_size) != (mae.latent_channels, mae.latent_size):
        raise ValueError("the two VAEs must have the same latent shape")
    data_config = DataConfig()
    dataset = ImgDataset(data_config.test_dir, data_config)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4,
                        pin_memory=device.type == "cuda", persistent_workers=True)
    stats = _empty_stats(mse.latent_channels, device)
    generator = torch.Generator(device=device).manual_seed(1234)
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        mse_mu, mse_logvar = mse.encode(images)
        mae_mu, mae_logvar = mae.encode(images)
        epsilon = torch.randn(mse_mu.shape, generator=generator, device=device)
        mse_sample = mse_mu + torch.exp(0.5 * mse_logvar) * epsilon
        mae_sample = mae_mu + torch.exp(0.5 * mae_logvar) * epsilon
        _update(stats, mse_mu, mae_mu, mse_sample, mae_sample)
    return {
        "mse_checkpoint": str(mse_checkpoint),
        "mae_checkpoint": str(mae_checkpoint),
        "latent_shape": [mse.latent_channels, mse.latent_size, mse.latent_size],
        "test_images": len(dataset),
        "feature_comparison": _finalize(stats),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mse-checkpoint", type=Path, required=True)
    parser.add_argument("--mae-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    result = compare(args.mse_checkpoint, args.mae_checkpoint, args.batch_size)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
