"""Compare image FID across several runs as guidance scale sweeps.

`plot_image_fid.py` draws grouped bars for one $w$ at a time, which turns a
sweep into a wall of bars.  With three runs and four scales, the interesting
story is the *shape* -- does the gap shrink as guidance grows? -- so lines are
the better encoding.

Usage:

    python plot_three_way_fid.py \
        --run "ch3 d128=5.163,4.688,4.337,3.933" \
        --run "ch3 d256=4.159,3.786,3.519,3.264" \
        --run "ch4 d128=4.875,4.426,4.088,3.757" \
        --output outputs_comparison_2026-11-30/three_way/fid_lines.png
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
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        metavar="LABEL::P1,P2,...",
        help="label and comma-separated FID values, one per guidance scale",
    )
    parser.add_argument(
        "--guidance-scales",
        type=float,
        nargs="+",
        default=[1.0, 1.25, 1.5, 2.0],
    )
    parser.add_argument(
        "--ceiling",
        action="append",
        default=[],
        metavar="LABEL::VALUE",
        help="horizontal reference line (e.g. a VAE decoder ceiling)",
    )
    parser.add_argument("--title", default="Image FID vs guidance scale")
    parser.add_argument("--subtitle", default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--json", type=Path, default=None, help="also write the parsed numbers"
    )
    return parser.parse_args()


def _split(spec: str) -> tuple[str, str]:
    # Labels may contain '=' or ':', so require the explicit '::' separator.
    if "::" not in spec:
        raise SystemExit(f"expected LABEL::VALUE, got {spec!r}")
    label, _, value = spec.partition("::")
    return label.strip(), value.strip()


def main() -> None:
    args = parse_args()
    if not args.run:
        raise SystemExit("pass at least one --run LABEL::P1,P2,...")
    if len(args.guidance_scales) < 2:
        raise SystemExit("need at least two guidance scales to draw a line")

    series = []
    for spec in args.run:
        label, value = _split(spec)
        values = [float(v) for v in value.split(",")]
        if len(values) != len(args.guidance_scales):
            raise SystemExit(
                f"{label}: {len(values)} values for "
                f"{len(args.guidance_scales)} guidance scales"
            )
        series.append((label, values))
    ceilings = [_split(spec) for spec in args.ceiling]

    fig, axis = plt.subplots(figsize=(6.6, 4.4), dpi=160)
    palette = ["#c23b22", "#2e6f9e", "#3f8f4f", "#a86b0f", "#7b4fa0"]
    markers = ["o", "s", "^", "D", "v"]
    for index, (label, values) in enumerate(series):
        axis.plot(
            args.guidance_scales,
            values,
            marker=markers[index % len(markers)],
            color=palette[index % len(palette)],
            linewidth=1.8,
            markersize=6,
            label=label,
        )
        # Annotate every point: the shape matters, but so do the numbers.
        for x, y in zip(args.guidance_scales, values):
            axis.annotate(
                f"{y:.2f}",
                (x, y),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=7.5,
                color=palette[index % len(palette)],
            )

    for label, value in ceilings:
        axis.axhline(
            float(value),
            color="0.45",
            linestyle="--",
            linewidth=1.1,
            label=f"{label} ceiling = {float(value):.2f}",
        )

    axis.set_xlabel("guidance scale w")
    axis.set_ylabel("image FID (lower is better)")
    axis.set_xticks(args.guidance_scales)
    axis.set_xticklabels([f"{w:g}" for w in args.guidance_scales])
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, frameon=False)
    if args.subtitle:
        axis.set_title(f"{args.title}\n{args.subtitle}", fontsize=9.5)
    else:
        axis.set_title(args.title)
    axis.margins(y=0.18)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    plt.close(fig)
    print(f"saved {args.output}")

    if args.json:
        payload = {
            "guidance_scales": args.guidance_scales,
            "runs": [
                {"label": label, "image_fid": values} for label, values in series
            ],
            "ceilings": [{"label": label, "value": float(value)} for label, value in ceilings],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2))
        print(f"saved {args.json}")


if __name__ == "__main__":
    main()
