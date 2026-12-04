"""VAE ceiling: image-space FID of a perfect flow for a given VAE.

A flow that samples latents *exactly* from the VAE posterior would decode the
same distribution as ``decode(encode(x))`` with posterior sampling.  Measuring
that distribution against the real test set gives the lower bound any flow can
reach in this VAE's latent space, in the same AlexNet feature space used by
``eval_image_fid.py``.  Any FID gap above this ceiling is the flow's own error.

Usage:

    python eval_vae_ceiling_fid.py \
        --vae-checkpoint outputs_.../vae_best.pt \
        --num-images 10000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import DataConfig
from dataset import ImgDataset
from eval_flow_guidance import _frechet, _gaussian_stats, _resolve_data_dir
from eval_image_fid import AlexNetFeatures
from vae import load_vae_from_ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--num-images", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_path = args.output or args.vae_checkpoint.parent / "vae_ceiling_fid.json"

    vae = load_vae_from_ckpt(str(args.vae_checkpoint)).to(device).eval()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)

    data_dir = _resolve_data_dir(args.data_dir)
    data_cfg = DataConfig(data_dir=str(data_dir))
    dataset = ImgDataset(data_dir=data_cfg.test_dir, data_config=data_cfg)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    torch.manual_seed(args.seed)
    real_list: list[torch.Tensor] = []
    decoded_list: list[torch.Tensor] = []
    seen = 0
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        tokens = vae.encode_tokens(images, sample_latent=True)
        decoded = vae.decode_tokens(tokens).clamp(0.0, 1.0)
        real_list.append(images)
        decoded_list.append(decoded)
        seen += images.shape[0]
        if seen >= args.num_images:
            break
    real = torch.cat(real_list)[: args.num_images]
    decoded = torch.cat(decoded_list)[: args.num_images]

    extractor = AlexNetFeatures().to(device)
    real_features = extractor(real).double()
    decoded_features = extractor(decoded).double()
    real_mean, real_cov = _gaussian_stats(real_features)
    decoded_mean, decoded_cov = _gaussian_stats(decoded_features)
    fid = _frechet(real_mean, real_cov, decoded_mean, decoded_cov)

    payload = {
        "vae_checkpoint": str(args.vae_checkpoint),
        "images": int(real.shape[0]),
        "seed": args.seed,
        "feature": "alexnet_pool5_256d",
        "image_fid_ceiling": fid,
        "note": "latents drawn from the VAE posterior (flow held perfect)",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
