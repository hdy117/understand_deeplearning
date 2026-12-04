# Classifier-free guidance sweep

- Flow checkpoint: `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_sampled_bs256_e160/flow_matching_best.pt` (model)
- VAE checkpoint: `outputs_vae_latent4_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt`
- Generated latents: 1000 per class, 50-step Euler
- Reference: 10,000 test posterior samples

| w | latent FID (global) | latent FID (per-class mean) | std ratio | outside 3σ | round-trip | inter/intra latent | inter/intra image |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.4059 | 375.1745 | 0.9384 | 0.00236 | 0.56217 | 0.1410 | 0.3100 |

Lower latent FID is closer to the real posterior distribution.
`inter/intra` compares between-class centroid distance with the
within-class spread; guidance is expected to raise it.
