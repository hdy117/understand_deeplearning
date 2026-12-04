"""Estimate how much of the Flow Matching loss is irreducible.

The training target is ``v = x1 - x0`` with ``x1`` a VAE posterior *sample*.
Two facts make the raw velocity MSE hard to read:

1. the source/target pair is stochastic, so even a perfect model cannot know
   which ``x1`` the noise ``x0`` will be paired with;
2. for i.i.d. unit Gaussians the best possible average loss over uniform ``t``
   is ``pi / 2``, already above the ~1.3 every run reports.

This script measures the reference points that bound the loss from below:

- ``constant``: predicting zero velocity, i.e. ``E ||v||^2``
- ``linear``: the best *linear* predictor of ``v`` from ``x_t`` per time, using
  the empirical covariance of real latents
- ``model``: an optional Flow checkpoint evaluated on the same samples

Comparing the model curve with the linear curve says whether the network is
actually extracting nonlinear structure, and how much room is left.

Usage:

    python analyze_velocity_floor.py \
        --flow-checkpoint outputs_.../flow_matching_best.pt \
        --data-dir data_rw
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import DEVICE, DataConfig, FlowMatchingModelConfig
from dataset import ImgDataset
from flow_matching import FlowMatching, load_flow_state_dict
from vae import load_vae_from_ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--flow-checkpoint",
        type=Path,
        action="append",
        default=None,
        help="repeatable; each checkpoint contributes a model loss curve",
    )
    parser.add_argument(
        "--vae-checkpoint",
        type=Path,
        default=None,
        help="defaults to the path recorded in the first Flow checkpoint",
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument(
        "--time-points",
        type=int,
        default=21,
        help="number of interior time points to evaluate",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    return parser.parse_args()


def _resolve_data_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    project_root = Path(__file__).parent
    for candidate in ("data_rw", "data"):
        if (project_root / candidate).exists():
            return project_root / candidate
    raise FileNotFoundError("no data directory found")


@torch.inference_mode()
def _encode_test_latents(
    vae,
    loader: DataLoader,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    torch.manual_seed(seed)
    latents: list[torch.Tensor] = []
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        latents.append(vae.encode_tokens(images, sample_latent=True).float())
    return torch.cat(latents)


def _linear_floor(
    covariance_x1: torch.Tensor,
    mean_square_v: torch.Tensor,
    time: float,
) -> torch.Tensor:
    """Best linear-predictor residual for one time point.

    Under ``x0 ~ N(0, I)`` and ``x1`` with empirical covariance ``S``:
    ``Cov(x_t, v) = t S - (1 - t) I`` and ``Cov(x_t) = (1-t)^2 I + t^2 S``.
    The optimal linear residual per element is
    ``E||v||^2/D - trace(C^T Cov(x_t)^{-1} C)/D``.
    """
    dimension = covariance_x1.shape[0]
    identity = torch.eye(dimension, dtype=covariance_x1.dtype).to(covariance_x1.device)
    cov_xt = (1.0 - time) ** 2 * identity + time**2 * covariance_x1
    cross = time * covariance_x1 - (1.0 - time) * identity
    ridge = 1e-6 * torch.trace(cov_xt) / dimension
    cov_xt = cov_xt + ridge * identity
    solved = torch.linalg.solve(cov_xt, cross)
    explained = (cross * solved).sum() / dimension
    return (mean_square_v - explained).clamp_min(0.0)


@torch.inference_mode()
def _model_loss_at_time(
    flow: FlowMatching,
    x0: torch.Tensor,
    x1: torch.Tensor,
    labels: torch.Tensor,
    time_value: float,
    batch_size: int,
) -> tuple[float, torch.Tensor]:
    """Return the model loss and its per-channel breakdown at one time."""
    channel_count = x1.shape[-1]
    total = 0.0
    per_channel = torch.zeros(channel_count, dtype=torch.float64, device=x1.device)
    count = 0
    for start in range(0, x1.shape[0], batch_size):
        chunk = slice(start, start + batch_size)
        current = min(batch_size, x1.shape[0] - start)
        time = torch.full((current, 1), time_value, device=x1.device)
        x_t = (1.0 - time_value) * x0[chunk] + time_value * x1[chunk]
        target = x1[chunk] - x0[chunk]
        prediction = flow(x_t, time, labels[chunk])
        squared = (prediction - target).square()
        total += float(squared.mean()) * current
        per_channel += squared.mean(dim=(0, 1)).double() * current
        count += current
    return total / count, per_channel / count


def main() -> None:
    args = parse_args()
    device = torch.device(DEVICE)
    args.output_dir.mkdir(parents=True, exist_ok=True)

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

    vae_checkpoint = args.vae_checkpoint
    if vae_checkpoint is None:
        if not args.flow_checkpoint:
            raise ValueError("pass --vae-checkpoint or a --flow-checkpoint")
        first = torch.load(
            args.flow_checkpoint[0], map_location="cpu", weights_only=False
        )
        vae_checkpoint = Path(first["vae_checkpoint"])
    vae = load_vae_from_ckpt(str(vae_checkpoint)).to(device).eval()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    x1 = _encode_test_latents(vae, test_loader, device, args.seed)
    labels = torch.stack(
        [test_dataset[index][1] for index in range(len(test_dataset))]
    ).to(device)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    x0 = torch.randn(x1.shape, device=device, generator=generator)

    dimension = x1.shape[1] * x1.shape[2]
    flat_x1 = x1.reshape(-1, dimension).double()
    mean_x1 = flat_x1.mean(dim=0)
    centered = flat_x1 - mean_x1
    covariance_x1 = centered.T @ centered / (flat_x1.shape[0] - 1)
    # Empirical constant-predictor loss on the actual sampled pairs.
    mean_square_v = float((x1 - x0).square().mean())
    analytic_mean_square_v = float((covariance_x1.trace() + dimension) / dimension)

    models: list[tuple[str, FlowMatching]] = []
    for path in args.flow_checkpoint or []:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        cfg = FlowMatchingModelConfig(**checkpoint["fm_model_config"])
        flow = FlowMatching(model_config=cfg, device=device)
        weights = checkpoint["model"]
        load_flow_state_dict(flow, weights, source=str(path))
        flow.eval()
        for parameter in flow.parameters():
            parameter.requires_grad_(False)
        models.append((str(path), flow))

    time_values = [
        0.005 + 0.99 * index / (args.time_points - 1)
        for index in range(args.time_points)
    ]
    rows = []
    channel_totals: dict[str, torch.Tensor] = {}
    for time_value in time_values:
        linear = float(
            _linear_floor(
                covariance_x1,
                torch.tensor(mean_square_v, dtype=torch.float64),
                time_value,
            )
        )
        row = {
            "time": time_value,
            "constant_floor": mean_square_v,
            "linear_floor": linear,
        }
        for name, flow in models:
            loss, per_channel = _model_loss_at_time(
                flow, x0, x1, labels, time_value, args.batch_size
            )
            row[name] = loss
            if name not in channel_totals:
                channel_totals[name] = torch.zeros_like(per_channel)
            channel_totals[name] += per_channel
        rows.append(row)
        model_cells = {
            Path(name).parent.name: round(value, 5)
            for name, value in row.items()
            if name not in {"time", "constant_floor", "linear_floor"}
        }
        print(
            json.dumps(
                {
                    "t": round(row["time"], 3),
                    "constant": round(row["constant_floor"], 5),
                    "linear": round(row["linear_floor"], 5),
                    **model_cells,
                }
            ),
            flush=True,
        )

    average_linear = sum(row["linear_floor"] for row in rows) / len(rows)
    average_model = {
        name: sum(row[name] for row in rows) / len(rows) for name, _ in models
    }

    # Per-channel decomposition, averaged over the time grid.  A channel whose
    # posterior noise dominates its signal (the MAE VAE's channel 2) has an
    # almost irreducible loss floor.
    channel_count = x1.shape[-1]
    per_channel_floor = []
    per_channel_constant = []
    for channel in range(channel_count):
        flat = x1[..., channel].reshape(-1, x1.shape[1]).double()
        mu = flat.mean(dim=0)
        centered_channel = flat - mu
        covariance = centered_channel.T @ centered_channel / (flat.shape[0] - 1)
        constant = float((x1[..., channel] - x0[..., channel]).square().mean())
        linear = sum(
            float(
                _linear_floor(
                    covariance,
                    torch.tensor(constant, dtype=torch.float64),
                    time_value,
                )
            )
            for time_value in time_values
        ) / len(time_values)
        per_channel_constant.append(constant)
        per_channel_floor.append(linear)
    per_channel_model = {
        name: (totals / len(time_values)).cpu().tolist()
        for name, totals in channel_totals.items()
    }

    # Analytic floor for i.i.d. unit Gaussians over uniform t: pi / 2.
    iid_floor = math.pi / 2.0

    payload = {
        "vae_checkpoint": str(vae_checkpoint),
        "reference_images": int(x1.shape[0]),
        "dimension": dimension,
        "mean_square_velocity": mean_square_v,
        "analytic_mean_square_velocity": analytic_mean_square_v,
        "iid_gaussian_average_floor": iid_floor,
        "average_linear_floor": average_linear,
        "average_model_loss": average_model,
        "per_channel_constant": per_channel_constant,
        "per_channel_linear_floor": per_channel_floor,
        "per_channel_model_loss": per_channel_model,
        "time_curve": rows,
    }
    json_path = args.output_dir / "velocity_floor.json"
    json_path.write_text(json.dumps(payload, indent=2))

    lines = [
        "# Velocity MSE floors",
        "",
        f"- VAE: `{vae_checkpoint}`",
        f"- Reference: {x1.shape[0]:,} test posterior samples, D = {dimension}",
        f"- Constant predictor (zero velocity): **{mean_square_v:.4f}**",
        f"- Best linear predictor, averaged over t: **{average_linear:.4f}**",
        f"- i.i.d. unit-Gaussian analytic floor: **{iid_floor:.4f}**",
    ]
    for name, value in average_model.items():
        lines.append(f"- Model `{Path(name).parent.name}`: **{value:.4f}**")
    lines.extend(
        [
            "",
            "## Per-channel decomposition (averaged over t)",
            "",
            "| channel | constant | linear floor | "
            + " | ".join(Path(name).parent.name for name, _ in models)
            + " |",
            "|---:|---:|---:|" + "---:|" * len(models),
        ]
    )
    for channel in range(channel_count):
        cells = " | ".join(
            f"{per_channel_model[name][channel]:.4f}" for name, _ in models
        )
        lines.append(
            f"| {channel} | {per_channel_constant[channel]:.4f} | "
            f"{per_channel_floor[channel]:.4f} | {cells} |"
        )
    lines.extend(
        [
            "",
            "| t | constant | linear floor | "
            + " | ".join(Path(name).parent.name for name, _ in models)
            + " |",
            "|---:|---:|---:|" + "---:|" * len(models),
        ]
    )
    for row in rows:
        model_cells = " | ".join(f"{row[name]:.4f}" for name, _ in models)
        lines.append(
            f"| {row['time']:.3f} | {row['constant_floor']:.4f} | "
            f"{row['linear_floor']:.4f} | {model_cells} |"
        )
    markdown_path = args.output_dir / "velocity_floor.md"
    markdown_path.write_text("\n".join(lines) + "\n")
    print(f"saved {json_path} and {markdown_path}")


if __name__ == "__main__":
    main()
