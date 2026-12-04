"""Two-panel summary: image FID and class purity for the three-way comparison.

The three runs differ in two knobs at once -- d_model and channel count -- so
the useful figure shows both metrics side by side and lets the reader see that
they point the same way for the d_model change (unlike the ch3-vs-ch4 case,
where they disagreed).

Left panel: image FID, one line per run, descending toward the VAE ceiling.
Right panel: class purity, one line per run, ascending toward 1.0.

Usage:

    python plot_three_way_summary.py --data outputs_comparison_2026-11-30/three_way/summary.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PALETTE = ["#c23b22", "#2e6f9e", "#3f8f4f", "#a86b0f", "#7b4fa0"]
MARKERS = ["o", "s", "^", "D", "v"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--title",
        default="d_model is the lever: d256 wins both metrics, channel count wins neither",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.data.read_text())
    runs = payload["runs"]
    scales = payload["guidance_scales"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 4.3), dpi=160)

    # FID is only measured at the scales the eval script was run on, so pair
    # each value with its own x instead of slicing by position -- the purity
    # series is longer than the FID series, and slicing puts the FID points on
    # the wrong scales.
    for index, run in enumerate(runs):
        color = PALETTE[index % len(PALETTE)]
        marker = MARKERS[index % len(MARKERS)]
        fid_pairs = [
            (w, v) for w, v in zip(scales, run.get("image_fid") or []) if v is not None
        ]
        purity_pairs = [
            (w, v) for w, v in zip(scales, run.get("purity") or []) if v is not None
        ]
        if fid_pairs:
            xs, ys = zip(*fid_pairs)
            left.plot(
                xs, ys,
                marker=marker, color=color, linewidth=1.8,
                markersize=6, label=run["label"],
            )
        if purity_pairs:
            xs, ys = zip(*purity_pairs)
            right.plot(
                xs, ys,
                marker=marker, color=color, linewidth=1.8,
                markersize=6, label=run["label"],
            )

    for ceiling in payload.get("ceilings", []):
        left.axhline(
            ceiling["value"], color="0.45", linestyle="--", linewidth=1.1,
            label=f"{ceiling['label']} = {ceiling['value']:.2f}",
        )

    left.set_title("Image FID  (lower is better)", fontsize=10.5)
    left.set_xlabel("guidance scale w")
    left.set_ylabel("image FID")
    left.grid(alpha=0.25)
    left.legend(fontsize=8, frameon=False)

    right.set_title("Class purity  (higher is better)", fontsize=10.5)
    right.set_xlabel("guidance scale w")
    right.set_ylabel("nearest-prototype accuracy")
    right.axhline(0.10, color="0.6", linestyle=":", linewidth=1.0)
    right.text(
        scales[0], 0.115, "chance = 0.10", fontsize=7.5, color="0.45",
    )
    right.grid(alpha=0.25)
    right.legend(fontsize=8, frameon=False)

    for axis in (left, right):
        axis.set_xticks(scales)
        axis.set_xticklabels([f"{w:g}" for w in scales])

    fig.suptitle(args.title, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
