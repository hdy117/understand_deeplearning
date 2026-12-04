"""Plot image-space FID across VAE variants and guidance scales.

Consumes the ``image_fid_*.json`` files written by ``eval_image_fid.py`` and
renders one grouped bar chart: x = guidance scale, one bar per run.  Latent
Frechet numbers are not comparable across VAEs, but image-space FID is, which
is exactly why this plot exists.

Usage:

    python plot_image_fid.py \
        --run "latent4 baseline::outputs_.../image_fid_model_w1.0.json" \
        --run "latent4 cfg w=1.25::outputs_.../image_fid_model_w1.25.json" \
        --run "latent3 ema w=1.25::outputs_.../image_fid_latent3_ema_w1.25.json" \
        --output results/image_fid_comparison.png

Labels use the ``::`` separator so they may freely contain ``=`` (e.g. ``w=1.25``).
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
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--title",
        default="Image-space FID across VAE variants and guidance scales",
    )
    parser.add_argument(
        "--subtitle",
        default=None,
        help="small caption under the title, e.g. the run configurations",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.run:
        raise SystemExit("pass at least one --run label=json")

    records = []
    for spec in args.run:
        # Labels may contain '=' (e.g. "w=1.25"), so a dedicated separator is
        # safer than splitting on '='.  Keep accepting the old '=' form too.
        if "::" in spec:
            label, _, path = spec.partition("::")
        else:
            label, _, path = spec.rpartition("=")
        payload = json.loads(Path(path).read_text())
        records.append((label, payload))

    fig, axis = plt.subplots(figsize=(max(6.0, 2.2 * len(records)), 4.0), dpi=160)
    palette = ["#c23b22", "#2e6f9e", "#3f8f4f", "#a86b0f", "#7b4fa0"]
    labels = [label for label, _ in records]
    values = [payload["image_fid"] for _, payload in records]
    colors = [palette[i % len(palette)] for i in range(len(records))]
    bars = axis.bar(range(len(records)), values, color=colors, width=0.62)
    for bar, value in zip(bars, values):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(values) * 0.015,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    axis.set_xticks(range(len(records)))
    axis.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    axis.set_ylabel("image FID (lower is better)")
    if args.subtitle:
        axis.set_title(f"{args.title}\n{args.subtitle}", fontsize=9.5)
    else:
        axis.set_title(args.title)
    axis.grid(axis="y", alpha=0.25)
    axis.margins(y=0.15)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
