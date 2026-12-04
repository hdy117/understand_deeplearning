"""Image-space FID proxy for Flow Matching checkpoints.

Latent Frechet distances are only comparable inside one VAE's latent space, so
they cannot rank a 3-channel VAE against a 4-channel one.  This script decodes
generated latents into 32x32 images and compares them with the real test set
through AlexNet features, giving a number that lives in the same image space
for every VAE variant.

Usage:

    python eval_image_fid.py \
        --checkpoint outputs_.../flow_matching_best.pt \
        --state-key ema_model --guidance-scale 1.0 \
        --samples-per-class 1000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader

from config import DEVICE, DataConfig, FlowMatchingModelConfig
from dataset import ImgDataset
from eval_flow_guidance import (
    _frechet,
    _gaussian_stats,
    _load_flow,
    _resolve_data_dir,
    _sample_flow_latents,
)
from vae import load_vae_from_ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--state-key", default="model", choices=("model", "ema_model"))
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--samples-per-class", type=int, default=1000)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


class AlexNetFeatures(torch.nn.Module):
    """AlexNet pool5 features for 32x32 images upsampled to 224x224."""

    def __init__(self) -> None:
        super().__init__()
        weights = torchvision.models.AlexNet_Weights.IMAGENET1K_V1
        self.features = torchvision.models.alexnet(weights=weights).features.eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        for parameter in self.parameters():
            parameter.requires_grad_(False)

    @torch.inference_mode()
    def forward(self, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        outputs: list[torch.Tensor] = []
        self.mean = self.mean.to(images.device)
        self.std = self.std.to(images.device)
        for start in range(0, images.shape[0], batch_size):
            chunk = images[start : start + batch_size].float().clamp(0.0, 1.0)
            chunk = F.interpolate(
                chunk, size=(224, 224), mode="bilinear", align_corners=False
            )
            chunk = (chunk - self.mean) / self.std
            features = self.features(chunk)
            features = F.adaptive_avg_pool2d(features, 1).flatten(1)
            outputs.append(features)
        return torch.cat(outputs)


def main() -> None:
    args = parse_args()
    device = torch.device(DEVICE)
    output_path = args.output or args.checkpoint.parent / (
        f"image_fid_{args.state_key}_w{args.guidance_scale:g}.json"
    )

    flow, checkpoint, latent_mean, latent_std = _load_flow(
        args.checkpoint, args.state_key, device
    )
    model_cfg = FlowMatchingModelConfig(**checkpoint["fm_model_config"])
    vae = load_vae_from_ckpt(str(checkpoint["vae_checkpoint"])).to(device).eval()
    for parameter in vae.parameters():
        parameter.requires_grad_(False)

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

    class_count = model_cfg.category_num
    per_class = args.samples_per_class
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    noise = torch.randn(
        per_class * class_count,
        model_cfg.num_tokens,
        model_cfg.latent_channels,
        device=device,
        generator=generator,
    )
    labels = torch.eye(class_count, device=device).repeat_interleave(
        per_class, dim=0
    )
    latents = _sample_flow_latents(
        flow,
        labels,
        noise,
        guidance_scale=args.guidance_scale,
        sampling_steps=args.sampling_steps,
        batch_size=args.batch_size,
        device=device,
    )
    generated = vae.decode_tokens(latents * latent_std + latent_mean).clamp(0.0, 1.0)

    real_batches = [
        images.to(device) for images, _ in test_loader
    ]
    real = torch.cat(real_batches)

    extractor = AlexNetFeatures().to(device)
    generated_features = extractor(generated).double()
    real_features = extractor(real).double()
    gen_mean, gen_cov = _gaussian_stats(generated_features)
    real_mean, real_cov = _gaussian_stats(real_features)
    fid = _frechet(real_mean, real_cov, gen_mean, gen_cov)

    payload = {
        "checkpoint": str(args.checkpoint),
        "state_key": args.state_key,
        "guidance_scale": args.guidance_scale,
        "samples_generated": int(generated.shape[0]),
        "reference_images": int(real.shape[0]),
        "feature": "alexnet_pool5_256d",
        "image_fid": fid,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
