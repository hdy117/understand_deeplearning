# Velocity MSE floors

- VAE: `outputs_vae_latent3_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt`
- Reference: 10,000 test posterior samples, D = 768
- Constant predictor (zero velocity): **1.9670**
- Best linear predictor, averaged over t: **1.3622**
- i.i.d. unit-Gaussian analytic floor: **1.5708**
- Model `outputs_flow_transformer_mae_latent3_ds2_conv2d_d256_h8_l12_cfg10_ema9999_sampled_bs128_e320`: **1.2153**

## Per-channel decomposition (averaged over t)

| channel | constant | linear floor | outputs_flow_transformer_mae_latent3_ds2_conv2d_d256_h8_l12_cfg10_ema9999_sampled_bs128_e320 |
|---:|---:|---:|---:|
| 0 | 1.9527 | 1.3688 | 1.3039 |
| 1 | 1.9853 | 1.3452 | 1.1116 |
| 2 | 1.9628 | 1.4153 | 1.2304 |

| t | constant | linear floor | outputs_flow_transformer_mae_latent3_ds2_conv2d_d256_h8_l12_cfg10_ema9999_sampled_bs128_e320 |
|---:|---:|---:|---:|
| 0.005 | 1.9670 | 0.9766 | 0.9557 |
| 0.054 | 1.9670 | 1.0662 | 1.0434 |
| 0.104 | 1.9670 | 1.1447 | 1.1185 |
| 0.153 | 1.9670 | 1.2158 | 1.1807 |
| 0.203 | 1.9670 | 1.2844 | 1.2312 |
| 0.253 | 1.9670 | 1.3523 | 1.2704 |
| 0.302 | 1.9670 | 1.4183 | 1.2973 |
| 0.351 | 1.9670 | 1.4801 | 1.3130 |
| 0.401 | 1.9670 | 1.5345 | 1.3204 |
| 0.451 | 1.9670 | 1.5783 | 1.3218 |
| 0.500 | 1.9670 | 1.6086 | 1.3199 |
| 0.549 | 1.9670 | 1.6227 | 1.3157 |
| 0.599 | 1.9670 | 1.6186 | 1.3091 |
| 0.648 | 1.9670 | 1.5948 | 1.2991 |
| 0.698 | 1.9670 | 1.5511 | 1.2840 |
| 0.747 | 1.9670 | 1.4885 | 1.2626 |
| 0.797 | 1.9670 | 1.4093 | 1.2337 |
| 0.846 | 1.9670 | 1.3173 | 1.1963 |
| 0.896 | 1.9670 | 1.2173 | 1.1493 |
| 0.945 | 1.9670 | 1.1143 | 1.0900 |
| 0.995 | 1.9670 | 1.0128 | 1.0093 |
