# Classifier-free guidance sweep

- Flow checkpoint: `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_sampled_ema9999_bs256_e160/flow_matching_best.pt` (ema_model)
- VAE checkpoint: `outputs_vae_latent4_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt`
- Generated latents: 1000 per class, 50-step Euler
- Reference: 10,000 test posterior samples

| w | latent FID (global) | latent FID (per-class mean) | std ratio | outside 3σ | round-trip | inter/intra latent | inter/intra image |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42.6159 | 377.6860 | 0.9542 | 0.00275 | 0.56831 | 0.1347 | 0.2953 |

Lower latent FID is closer to the real posterior distribution.
`inter/intra` compares between-class centroid distance with the
within-class spread; guidance is expected to raise it.
