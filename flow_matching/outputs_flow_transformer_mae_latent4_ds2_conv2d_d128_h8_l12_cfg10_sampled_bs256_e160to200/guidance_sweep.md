# Classifier-free guidance sweep

- Flow checkpoint: `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200/flow_matching_best.pt` (model)
- VAE checkpoint: `outputs_vae_latent4_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt`
- Generated latents: 1000 per class, 50-step Euler
- Reference: 10,000 test posterior samples

| w | latent FID (global) | latent FID (per-class mean) | std ratio | outside 3σ | round-trip | inter/intra latent | inter/intra image |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 43.8073 | 414.8887 | 0.9453 | 0.00261 | 0.56454 | 0.0309 | 0.0276 |
| 1 | 43.0577 | 375.6808 | 0.9473 | 0.00258 | 0.56566 | 0.1365 | 0.3037 |
| 1.25 | 43.0805 | 375.4627 | 0.9523 | 0.00269 | 0.56675 | 0.1663 | 0.3723 |
| 1.5 | 43.7159 | 378.5555 | 0.9587 | 0.00282 | 0.56808 | 0.1948 | 0.4366 |
| 2 | 47.3474 | 392.6535 | 0.9751 | 0.00322 | 0.57141 | 0.2474 | 0.5500 |
| 3 | 64.5324 | 441.8536 | 1.0156 | 0.00444 | 0.58041 | 0.3358 | 0.7274 |
| 4 | 92.6665 | 506.1988 | 1.0600 | 0.00621 | 0.59281 | 0.4059 | 0.8554 |

Lower latent FID is closer to the real posterior distribution.
`inter/intra` compares between-class centroid distance with the
within-class spread; guidance is expected to raise it.
