# Velocity MSE floors

- VAE: `outputs_vae_latent4_ds2_h32_64_64_64_mae_kl1p25e5_bs256_e100/vae_best.pt`
- Reference: 10,000 test posterior samples, D = 1024
- Constant predictor (zero velocity): **1.9740**
- Best linear predictor, averaged over t: **1.3990**
- i.i.d. unit-Gaussian analytic floor: **1.5708**
- Model `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_sampled_bs256_e160`: **1.3121**
- Model `outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200`: **1.3099**

## Per-channel decomposition (averaged over t)

| channel | constant | linear floor | outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_sampled_bs256_e160 | outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200 |
|---:|---:|---:|---:|---:|
| 0 | 1.9881 | 1.3375 | 1.1289 | 1.1250 |
| 1 | 1.9680 | 1.4183 | 1.2649 | 1.2618 |
| 2 | 1.9864 | 1.5339 | 1.5377 | 1.5376 |
| 3 | 1.9536 | 1.3747 | 1.3170 | 1.3154 |

| t | constant | linear floor | outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_sampled_bs256_e160 | outputs_flow_transformer_mae_latent4_ds2_conv2d_d128_h8_l12_cfg10_sampled_bs256_e160to200 |
|---:|---:|---:|---:|---:|
| 0.005 | 1.9740 | 0.9837 | 0.9687 | 0.9686 |
| 0.054 | 1.9740 | 1.0768 | 1.0603 | 1.0600 |
| 0.104 | 1.9740 | 1.1633 | 1.1454 | 1.1449 |
| 0.153 | 1.9740 | 1.2458 | 1.2244 | 1.2236 |
| 0.203 | 1.9740 | 1.3272 | 1.2980 | 1.2967 |
| 0.253 | 1.9740 | 1.4078 | 1.3648 | 1.3631 |
| 0.302 | 1.9740 | 1.4849 | 1.4222 | 1.4197 |
| 0.351 | 1.9740 | 1.5551 | 1.4673 | 1.4641 |
| 0.401 | 1.9740 | 1.6141 | 1.4983 | 1.4945 |
| 0.451 | 1.9740 | 1.6582 | 1.5149 | 1.5108 |
| 0.500 | 1.9740 | 1.6840 | 1.5177 | 1.5135 |
| 0.549 | 1.9740 | 1.6896 | 1.5080 | 1.5039 |
| 0.599 | 1.9740 | 1.6740 | 1.4869 | 1.4830 |
| 0.648 | 1.9740 | 1.6375 | 1.4555 | 1.4519 |
| 0.698 | 1.9740 | 1.5814 | 1.4147 | 1.4115 |
| 0.747 | 1.9740 | 1.5079 | 1.3656 | 1.3628 |
| 0.797 | 1.9740 | 1.4203 | 1.3091 | 1.3069 |
| 0.846 | 1.9740 | 1.3225 | 1.2461 | 1.2444 |
| 0.896 | 1.9740 | 1.2190 | 1.1766 | 1.1756 |
| 0.945 | 1.9740 | 1.1143 | 1.0996 | 1.0991 |
| 0.995 | 1.9740 | 1.0123 | 1.0107 | 1.0103 |
