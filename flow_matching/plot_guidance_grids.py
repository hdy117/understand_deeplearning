"""Render side-by-side guidance grids for paired Flow Matching checkpoints.

The evaluation scripts (`eval_flow_guidance.py`, `eval_image_fid.py`) can save a
single grid per guidance scale, but comparing two runs then means opening many
PNGs and mentally placing them next to each other.  This script generates the
same latents for every run and every guidance scale, decodes them, and writes:

- one row = one guidance scale, one column = one run
- a single combined figure per knob (`--mode grid`)
- one standalone grid per (run, w) pair (`--mode per-run`)

Crucially, the noise tensor is drawn once from a fixed seed and reused for
*every* guidance scale and *every* run, so each cell differs only by the
velocity field being integrated.

Usage:

    python plot_guidance_grids.py \
        --run "ch3=outputs_paired_ch3_.../flow_matching_best.pt" \
        --run "ch4=outputs_paired_ch4_.../flow_matching_best.pt" \
        --guidance-scales 1.0 1.5 2.0 3.0 \
        --samples-per-class 10 \
        --output-dir outputs_comparison_2026-11-30
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from config import DEVICE, DataConfig
from dataset import ImgDataset
from eval_flow_guidance import _load_flow, _resolve_data_dir, _sample_flow_latents
from vae import load_vae_from_ckpt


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


@dataclass
class Run:
    label: str
    checkpoint: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="LABEL::CHECKPOINT",
        help="run label and Flow checkpoint path, repeatable",
    )
    parser.add_argument(
        "--guidance-scales",
        type=float,
        nargs="+",
        default=[0.0, 1.0, 1.5, 2.0, 3.0],
    )
    parser.add_argument("--state-key", default="ema_model")
    parser.add_argument("--samples-per-class", type=int, default=10)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--mode",
        default="grid",
        choices=("grid", "per-run", "both"),
        help="grid: one combined figure; per-run: one PNG per (run, w)",
    )
    parser.add_argument(
        "--reference",
        default="real",
        choices=("real", "none"),
        help="include a real-image reference row",
    )
    parser.add_argument(
        "--title",
        default="Guidance sweep -- same noise seed, same initials",
        help="overview figure title",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _parse_runs(specs: list[str]) -> list[Run]:
    runs: list[Run] = []
    for spec in specs:
        if "::" in spec:
            label, _, path = spec.partition("::")
        else:
            label, _, path = spec.rpartition("=")
        label = label.strip()
        checkpoint = Path(path.strip())
        if not label:
            raise ValueError(f"run spec is missing a label: {spec!r}")
        if not checkpoint.exists():
            raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
        runs.append(Run(label=label, checkpoint=checkpoint))
    if not runs:
        raise ValueError("at least one --run is required")
    return runs


def _sample_grid_images(
    flow,
    noise: torch.Tensor,
    labels: torch.Tensor,
    guidance_scale: float,
    *,
    sampling_steps: int,
    batch_size: int,
    device: torch.device,
    latent_mean: torch.Tensor,
    latent_std: torch.Tensor,
    vae,
) -> torch.Tensor:
    latents = _sample_flow_latents(
        flow,
        labels,
        noise,
        guidance_scale=guidance_scale,
        sampling_steps=sampling_steps,
        batch_size=batch_size,
        device=device,
    )
    return vae.decode_tokens(latents * latent_std + latent_mean).clamp(0.0, 1.0)


def _to_numpy_grid(images: torch.Tensor, nrow: int) -> "np.ndarray":
    grid = torchvision.utils.make_grid(images.detach().cpu(), nrow=nrow, padding=2)
    return grid.permute(1, 2, 0).numpy()


def _draw_overview(
    runs: list[Run],
    guidance_scales: list[float],
    decoded: dict[str, dict[float, torch.Tensor]],
    real_grid: "np.ndarray | None",
    per_class: int,
    output_path: Path,
    title: str,
) -> None:
    """Rows = runs, columns = guidance scales, in one square-cell grid."""
    del real_grid  # the overview is about the two runs; real lives in the
    # per-scale figures below, where three rows still read at full size.
    row_count = len(runs)
    column_count = len(guidance_scales)
    side = 2.05  # inches per grid cell
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(column_count * side, row_count * side * 1.10),
        squeeze=False,
    )
    for row, run in enumerate(runs):
        for column, scale in enumerate(guidance_scales):
            axis = axes[row][column]
            axis.imshow(_to_numpy_grid(decoded[run.label][scale], per_class))
            axis.set_xticks([])
            axis.set_yticks([])
            if column == 0:
                axis.set_ylabel(run.label, fontsize=11, rotation=0, ha="right", va="center")
            if row == 0:
                axis.set_title(f"w = {scale:g}", fontsize=11)
    fig.suptitle(title, fontsize=12.5, y=0.995)
    fig.subplots_adjust(
        left=0.055, right=0.995, top=0.865, bottom=0.01, wspace=0.05, hspace=0.05
    )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"saved {output_path}", flush=True)


def _draw_single_scale(
    runs: list[Run],
    scale: float,
    decoded: dict[str, dict[float, torch.Tensor]],
    real_grid: "np.ndarray | None",
    per_class: int,
    output_path: Path,
) -> None:
    """Rows = {real, run...} stacked vertically for one guidance scale."""
    row_count = len(runs) + (1 if real_grid is not None else 0)
    # Every grid is ``per_class`` tiles wide and ``per_class`` tiles tall, so a
    # square cell keeps the tiles square.  A too-wide figure squeezes each
    # ``imshow`` (aspect='equal') into a thin band with dead space around it.
    side = 3.6
    fig, axes = plt.subplots(
        row_count,
        1,
        figsize=(side, row_count * side),
        squeeze=False,
    )
    row = 0
    # Long run labels ("ch3_d256") get clipped by a fixed left margin, so scale
    # it with the longest label actually used.
    longest = max(len(run.label) for run in runs)
    left_margin = min(0.30, 0.055 + 0.020 * longest)
    if real_grid is not None:
        axis = axes[row][0]
        axis.imshow(real_grid)
        axis.set_ylabel("real", fontsize=11, rotation=0, ha="right", va="center")
        axis.set_xticks([])
        axis.set_yticks([])
        row += 1
    for run in runs:
        axis = axes[row][0]
        axis.imshow(_to_numpy_grid(decoded[run.label][scale], per_class))
        axis.set_ylabel(run.label, fontsize=11, rotation=0, ha="right", va="center")
        axis.set_xticks([])
        axis.set_yticks([])
        row += 1
    axes[0][0].set_title(f"w = {scale:g}   (shared noise seed)", fontsize=11)
    fig.subplots_adjust(
        left=left_margin, right=0.995, top=0.945, bottom=0.005, hspace=0.06
    )
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"saved {output_path}", flush=True)


def main() -> None:
    args = parse_args()
    device = torch.device(DEVICE)
    runs = _parse_runs(args.run)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Draw the noise once, at the widest channel count, then slice per run.  A
    # ch3 run and a ch4 run then see literally the same numbers in channels
    # 0..2, which is what makes the side-by-side comparison paired rather than
    # merely "same seed, different tensor shape".
    class_count = 10
    per_class = args.samples_per_class
    max_channels = 0
    configs: dict[str, dict] = {}
    for run in runs:
        _, checkpoint, _, _ = _load_flow(run.checkpoint, args.state_key, device)
        cfg = checkpoint["fm_model_config"]
        configs[run.label] = cfg
        max_channels = max(max_channels, int(cfg["latent_channels"]))
    token_count = int(configs[runs[0].label]["num_tokens"])
    for label, cfg in configs.items():
        if int(cfg["num_tokens"]) != token_count:
            raise ValueError(
                f"num_tokens mismatch: {runs[0].label}={token_count} "
                f"vs {label}={cfg['num_tokens']}"
            )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    labels = torch.eye(class_count, device=device).repeat_interleave(per_class, 0)
    noise_full = torch.randn(
        class_count * per_class,
        token_count,
        max_channels,
        device=device,
        generator=generator,
    )

    real_grid = None
    if args.reference == "real":
        data_dir = _resolve_data_dir(args.data_dir)
        data_cfg = DataConfig(data_dir=str(data_dir))
        test_dataset = ImgDataset(data_dir=data_cfg.test_dir, data_config=data_cfg)
        picker = torch.Generator().manual_seed(args.seed)
        # Sort every test image into its class once, then take the first
        # ``per_class`` of each class -- O(N) instead of O(10N).
        by_class: list[list[int]] = [[] for _ in range(class_count)]
        for index in range(len(test_dataset)):
            label_index = int(test_dataset[index][1].argmax().item())
            by_class[label_index].append(index)
        indices: list[int] = []
        for class_index in range(class_count):
            members = by_class[class_index]
            order = torch.randperm(len(members), generator=picker)[:per_class]
            indices.extend(members[int(o)] for o in order)
        real_grid = _to_numpy_grid(
            torch.stack([test_dataset[i][0] for i in indices]), per_class
        )

    # Per-run, per-scale decode.  Slice the shared noise to the run's channel
    # count so ch3 sees exactly channels 0..2 of the tensor ch4 sees.
    decoded: dict[str, dict[float, torch.Tensor]] = {run.label: {} for run in runs}
    latents_stats: dict[str, dict[float, dict[str, float]]] = {
        run.label: {} for run in runs
    }
    for run in runs:
        flow, checkpoint, latent_mean, latent_std = _load_flow(
            run.checkpoint, args.state_key, device
        )
        cfg = checkpoint["fm_model_config"]
        channels = int(cfg["latent_channels"])
        noise = noise_full[:, :, :channels]
        vae = load_vae_from_ckpt(str(checkpoint["vae_checkpoint"])).to(device).eval()
        for parameter in vae.parameters():
            parameter.requires_grad_(False)
        for scale in args.guidance_scales:
            images = _sample_grid_images(
                flow,
                noise,
                labels,
                scale,
                sampling_steps=args.sampling_steps,
                batch_size=args.batch_size,
                device=device,
                latent_mean=latent_mean,
                latent_std=latent_std,
                vae=vae,
            )
            decoded[run.label][scale] = images
            pixel_mean = images.mean().item()
            pixel_std = images.std().item()
            latents_stats[run.label][float(scale)] = {
                "pixel_mean": float(pixel_mean),
                "pixel_std": float(pixel_std),
            }
            print(
                f"{run.label:>8s}  w={scale:4g}  "
                f"pixel_mean={pixel_mean:.3f}  pixel_std={pixel_std:.3f}",
                flush=True,
            )

    if args.mode in ("grid", "both"):
        for scale in args.guidance_scales:
            _draw_single_scale(
                runs,
                scale,
                decoded,
                real_grid,
                per_class,
                args.output_dir / f"guidance_compare_w{scale:g}.png",
            )
        _draw_overview(
            runs,
            args.guidance_scales,
            decoded,
            real_grid,
            per_class,
            args.output_dir / "guidance_overview_all_w.png",
            args.title,
        )

    if args.mode in ("per-run", "both"):
        for run in runs:
            for scale in args.guidance_scales:
                grid = torchvision.utils.make_grid(
                    decoded[run.label][scale].detach().cpu(),
                    nrow=per_class,
                    padding=2,
                )
                path = args.output_dir / f"guidance_grid_{run.label}_w{scale:g}.png"
                torchvision.utils.save_image(grid, path)
                print(f"saved {path}", flush=True)

    payload = {
        "runs": [
            {
                "label": run.label,
                "checkpoint": str(run.checkpoint),
            }
            for run in runs
        ],
        "state_key": args.state_key,
        "guidance_scales": args.guidance_scales,
        "samples_per_class": args.samples_per_class,
        "sampling_steps": args.sampling_steps,
        "seed": args.seed,
        "pixel_stats": latents_stats,
    }
    json_path = args.output_dir / "guidance_grids.json"
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"saved {json_path}", flush=True)


if __name__ == "__main__":
    main()
