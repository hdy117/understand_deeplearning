# Classifier-free guidance sweep

- Flow checkpoint: `outputs_flow_transformer_mae_latent3_ds2_conv2d_d256_h8_l12_cfg10_ema9999_sampled_bs128_e320/flow_matching_best.pt` (ema_model)
- VAE checkpoint: `outputs_vae_latent3_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt`
- Generated latents: 1000 per class, 50-step Euler
- Reference: 10,000 test posterior samples

| w | latent FID (global) | latent FID (per-class mean) | std ratio | outside 3σ | round-trip | inter/intra latent | inter/intra image |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 22.6288 | 192.3791 | 0.9505 | 0.00311 | 0.36524 | 0.1584 | 0.2909 |
| 1.25 | 22.5662 | 193.3083 | 0.9575 | 0.00328 | 0.36694 | 0.1889 | 0.3482 |
| 1.5 | 22.8559 | 196.6065 | 0.9661 | 0.00348 | 0.36906 | 0.2162 | 0.3985 |
| 2 | 24.6507 | 207.6317 | 0.9868 | 0.00399 | 0.37427 | 0.2627 | 0.4808 |

Lower latent FID is closer to the real posterior distribution.
`inter/intra` compares between-class centroid distance with the
within-class spread; guidance is expected to raise it.
