"""Plot a classifier-free guidance sweep produced by eval_flow_guidance.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="optional pre-CFG sweep used as a horizontal reference",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    payload = json.loads(args.sweep.read_text())
    scales = sorted(
        (float(key), value) for key, value in payload["results"].items()
    )
    w = [scale for scale, _ in scales]
    frechet = [metrics["latent_frechet_global"] for _, metrics in scales]
    separation = [
        metrics["image_geometry"]["inter_over_intra"] for _, metrics in scales
    ]
    std_ratio = [metrics["mean_std_ratio"] for _, metrics in scales]

    baseline_frechet = None
    if args.baseline is not None:
        baseline = json.loads(args.baseline.read_text())
        baseline_frechet = baseline["results"]["1"]["latent_frechet_global"]

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), dpi=160)
    axes[0].plot(w, frechet, "o-", color="#e4572e")
    if baseline_frechet is not None:
        axes[0].axhline(
            baseline_frechet, color="#888", ls="--", lw=1.2,
            label="pre-CFG baseline",
        )
        axes[0].legend(fontsize=8)
    axes[0].set_title("Latent Frechet distance")
    axes[0].set_ylabel("distance (lower is better)")

    axes[1].plot(w, separation, "o-", color="#1f3a93")
    axes[1].set_title("Class separation")
    axes[1].set_ylabel("inter-class / intra-class")

    axes[2].plot(w, std_ratio, "o-", color="#17a398")
    axes[2].axhline(1.0, color="#888", ls=":", lw=1.0)
    axes[2].set_title("Marginal std ratio")
    axes[2].set_ylabel("generated / real")

    for axis in axes:
        axis.set_xlabel("guidance scale w")
        axis.grid(alpha=0.25)
    fig.suptitle("Classifier-free guidance sweep (d128 Flow, CIFAR-10 VAE latents)")
    fig.tight_layout()
    output = args.output or args.sweep.parent / "guidance_sweep.png"
    fig.savefig(output)
    print(f"saved {output}")


if __name__ == "__main__":
    main()
