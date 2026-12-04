"""Measure per-class purity of generated grids in AlexNet feature space.

Eyeballing a grid tells you "row 3 looks like birds", but a claim like "ch4's
class purity at w=1 is higher than ch3's" needs a number.  This script
regenerates exactly the latents used by `plot_guidance_grids.py` (same seed,
same channel slicing) and scores every generated cell by its nearest class
prototype.

Why AlexNet features and not raw pixels: CIFAR-10's deer / horse / frog are all
green-brown blobs, so a pixel-space prototype mixes them up and the number says
more about palette than about content.  AlexNet pool5 is the same feature the
image FID uses, so purity and FID share a notion of "looks like the class", and
it is computed in image space, which keeps the two-VAE comparison fair.

For each run we report:

- ``row_purity``: for each class row, the fraction of its cells whose nearest
  class prototype is its own class
- ``mean_purity``: the average over the ten rows; 0.10 is chance
- ``confusion``: the full 10x10 count matrix, so one bad row stays visible

Usage:

    python measure_grid_purity.py \
        --run "ch3=outputs_paired_ch3_.../flow_matching_best.pt" \
        --run "ch4=outputs_paired_ch4_.../flow_matching_best.pt" \
        --guidance-scales 0 1 1.5 2 2.5 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from config import DEVICE, DataConfig
from dataset import ImgDataset
from eval_flow_guidance import _load_flow, _resolve_data_dir, _sample_flow_latents
from eval_image_fid import AlexNetFeatures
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="LABEL::CHECKPOINT",
    )
    parser.add_argument("--state-key", default="ema_model")
    parser.add_argument(
        "--guidance-scales",
        type=float,
        nargs="+",
        default=[0.0, 1.0, 1.5, 2.0, 2.5, 3.0],
    )
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument(
        "--prototype-per-class",
        type=int,
        default=200,
        help="real test images averaged into each class prototype",
    )
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _parse_runs(specs: list[str]) -> list[tuple[str, Path]]:
    runs = []
    for spec in specs:
        if "::" in spec:
            label, _, path = spec.partition("::")
        else:
            label, _, path = spec.rpartition("=")
        checkpoint = Path(path.strip())
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        runs.append((label.strip(), checkpoint))
    if not runs:
        raise ValueError("at least one --run is required")
    return runs


def _class_prototypes(
    dataset: ImgDataset,
    per_class: int,
    device: torch.device,
) -> torch.Tensor:
    """Mean AlexNet pool5 feature per class, shape [10, 256]."""
    by_class: list[list[int]] = [[] for _ in range(10)]
    for index in range(len(dataset)):
        by_class[int(dataset[index][1].argmax().item())].append(index)
    extractor = AlexNetFeatures().to(device)
    prototypes = []
    for class_index in range(10):
        members = by_class[class_index][:per_class]
        images = torch.stack([dataset[i][0] for i in members]).to(device)
        features = extractor(images).double()
        prototypes.append(features.mean(dim=0))
    return torch.stack(prototypes)


def _purity(
    features: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
) -> dict:
    """Nearest-prototype accuracy per class row plus the confusion matrix."""
    distances = torch.cdist(features.double(), prototypes)
    predicted = distances.argmin(dim=1)
    target = labels.argmax(dim=1)
    class_count = prototypes.shape[0]
    confusion = torch.zeros(class_count, class_count, dtype=torch.long)
    for truth, guess in zip(target.tolist(), predicted.tolist()):
        confusion[truth, guess] += 1
    row_purity = (
        confusion.diagonal().float() / confusion.sum(dim=1).clamp_min(1).float()
    )
    return {
        "mean_purity": float(row_purity.mean()),
        "row_purity": row_purity.tolist(),
        "confusion": confusion.tolist(),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(DEVICE)
    runs = _parse_runs(args.run)

    data_dir = _resolve_data_dir(args.data_dir)
    data_cfg = DataConfig(data_dir=str(data_dir))
    test_dataset = ImgDataset(data_dir=data_cfg.test_dir, data_config=data_cfg)
    prototypes = _class_prototypes(test_dataset, args.prototype_per_class, device)
    extractor = AlexNetFeatures().to(device)

    class_count = 10
    per_class = args.samples_per_class
    labels = torch.eye(class_count, device=device).repeat_interleave(per_class, 0)

    # Same construction as plot_guidance_grids.py: one wide noise tensor, sliced.
    max_channels = 0
    configs: dict[str, dict] = {}
    for label, checkpoint_path in runs:
        _, checkpoint, _, _ = _load_flow(checkpoint_path, args.state_key, device)
        configs[label] = checkpoint["fm_model_config"]
        max_channels = max(max_channels, int(configs[label]["latent_channels"]))
    token_count = int(configs[runs[0][0]]["num_tokens"])
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noise_full = torch.randn(
        class_count * per_class,
        token_count,
        max_channels,
        device=device,
        generator=generator,
    )

    results: dict[str, dict[str, dict]] = {}
    for label, checkpoint_path in runs:
        flow, checkpoint, latent_mean, latent_std = _load_flow(
            checkpoint_path, args.state_key, device
        )
        channels = int(checkpoint["fm_model_config"]["latent_channels"])
        noise = noise_full[:, :, :channels]
        vae = load_vae_from_ckpt(str(checkpoint["vae_checkpoint"])).to(device).eval()
        for parameter in vae.parameters():
            parameter.requires_grad_(False)
        results[label] = {}
        for scale in args.guidance_scales:
            latents = _sample_flow_latents(
                flow,
                labels,
                noise,
                guidance_scale=scale,
                sampling_steps=args.sampling_steps,
                batch_size=args.batch_size,
                device=device,
            )
            images = vae.decode_tokens(latents * latent_std + latent_mean).clamp(0.0, 1.0)
            features = extractor(images)
            metrics = _purity(features, labels, prototypes)
            results[label][f"{scale:g}"] = metrics
            print(
                f"{label:>6s}  w={scale:4g}  purity={metrics['mean_purity']:.3f}",
                flush=True,
            )

    payload = {
        "runs": [{"label": label, "checkpoint": str(path)} for label, path in runs],
        "state_key": args.state_key,
        "guidance_scales": args.guidance_scales,
        "samples_per_class": args.samples_per_class,
        "prototype_per_class": args.prototype_per_class,
        "seed": args.seed,
        "category_names": CATEGORY_NAMES,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2))
    print(f"saved {args.output}", flush=True)

    lines = [
        "# Class purity of generated grids",
        "",
        "Nearest-prototype accuracy of each generated cell against mean real "
        "test images of the ten classes.  Higher is better; 0.10 is chance.",
        "",
    ]
    run_labels = [label for label, _ in runs]
    lines.append("| w | " + " | ".join(run_labels) + " |")
    lines.append("|---:|" + "---:|" * len(run_labels))
    for scale in args.guidance_scales:
        key = f"{scale:g}"
        cells = []
        for label in run_labels:
            value = results[label][key]["mean_purity"]
            cells.append(f"{value:.3f}")
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines.append("")
    for label, _ in runs:
        lines.append(f"## {label} — per-class purity")
        lines.append("")
        header = "| w | " + " | ".join(CATEGORY_NAMES) + " |"
        divider = "|---:|" + "---:|" * len(CATEGORY_NAMES)
        lines.append(header)
        lines.append(divider)
        for scale in args.guidance_scales:
            row = results[label][f"{scale:g}"]["row_purity"]
            cells = " | ".join(f"{v:.2f}" for v in row)
            lines.append(f"| {scale:g} | {cells} |")
        lines.append("")
    markdown_path = args.output.with_suffix(".md")
    markdown_path.write_text("\n".join(lines))
    print(f"saved {markdown_path}", flush=True)


if __name__ == "__main__":
    main()
