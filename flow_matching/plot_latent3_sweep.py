"""Plot latent3 flow: latent Frechet, class separation, and image FID vs w.

Builds a four-panel figure from the JSON artifacts of one run:
- ``sweep_ema/guidance_sweep.json`` (latent Frechet, separation, std ratio)
- ``image_fid_*.json`` files written by ``eval_image_fid.py``

The fourth panel adds the VAE ceiling line so the reader can see how much of
the gap is flow error versus decoder limit.

Usage:

    python plot_latent3_sweep.py \
        --run outputs_flow_transformer_mae_latent3_.../ \
        --ceiling outputs_vae_latent3_.../vae_ceiling_fid.json \
        --output results/latent3_sweep.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--ceiling", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_image_fids(run_dir: Path) -> dict[float, float]:
    values: dict[float, float] = {}
    for path in run_dir.glob("image_fid_*.json"):
        payload = json.loads(path.read_text())
        values[round(float(payload["guidance_scale"]), 3)] = payload["image_fid"]
    return values


def main() -> None:
    args = parse_args()
    sweep = json.loads((args.run / "sweep_ema" / "guidance_sweep.json").read_text())
    results = sorted((float(k), v) for k, v in sweep["results"].items())
    w = [key for key, _ in results]
    frechet = [m["latent_frechet_global"] for _, m in results]
    separation = [m["image_geometry"]["inter_over_intra"] for _, m in results]
    std_ratio = [m["mean_std_ratio"] for _, m in results]
    image_fid = load_image_fids(args.run)

    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.6), dpi=160)

    axes[0].plot(w, frechet, "o-", color="#e4572e")
    axes[0].set_title("Latent Frechet")
    axes[0].set_ylabel("distance (lower is better)")

    axes[1].plot(w, separation, "o-", color="#1f3a93")
    axes[1].set_title("Class separation")
    axes[1].set_ylabel("inter-class / intra-class (image)")

    axes[2].plot(w, std_ratio, "o-", color="#17a398")
    axes[2].axhline(1.0, color="#888", ls=":", lw=1.0)
    axes[2].set_title("Marginal std ratio")
    axes[2].set_ylabel("generated / real")

    if image_fid:
        fid_w = sorted(image_fid)
        axes[3].plot(fid_w, [image_fid[key] for key in fid_w], "o-", color="#a86b0f")
    if args.ceiling is not None:
        ceiling = json.loads(args.ceiling.read_text())["image_fid_ceiling"]
        axes[3].axhline(
            ceiling, color="#555", ls="--", lw=1.2,
            label=f"VAE ceiling {ceiling:.2f}",
        )
        axes[3].legend(fontsize=8)
    axes[3].set_title("Image FID")
    axes[3].set_ylabel("AlexNet pool5 FID (lower is better)")

    for axis in axes:
        axis.set_xlabel("guidance scale w")
        axis.grid(alpha=0.25)
    fig.suptitle(
        "3-channel Flow + CFG + EMA: four views of the guidance trade-off",
        fontsize=11,
    )
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
