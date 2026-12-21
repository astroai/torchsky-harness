# Test 1 (`(F6)` Calculus) — Accuracy Gate & Cost Report

Mode: `gpu-full` · Device: `cuda` · PyTorch `2.14.0+cu126`

## 1. Accuracy & Section 2.4 Gate Table

| PSF | Candidate / Config | dtype | Pt max err/peak | Multi-scale err/peak | Flux spread | Centroid err [px] | 3x3 enc err | Adjoint rel err | Gate (<=1e-3) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| NIRCam_F090W_opt | CandA_iso_M34_gl3norm (M=34, opt_rms=0.029) | float64 | 6.82e-03 | 3.69e-03 | 2.85e-06 | 1.67e-02 | 5.45e-04 | 1.95e-17 | FAIL |
| NIRCam_F090W_opt | CandA_spikes_M94_gl3norm (M=94, opt_rms=0.027) | float64 | 6.18e-03 | 3.14e-03 | 2.35e-06 | 1.14e-02 | 6.88e-04 | 1.63e-17 | FAIL |
| NIRCam_F090W_opt | CandB_FFT_O3_sg0.75 | float64 | 5.34e-04 | 5.65e-04 | 3.33e-16 | 1.08e-04 | 1.02e-04 | 8.63e-19 | PASS |
| NIRCam_F090W_opt | CandB_FFT_O3_sg0.95 | float64 | 1.30e-05 | 1.33e-05 | 4.44e-16 | 1.21e-05 | 6.69e-06 | 8.63e-19 | PASS |
| NIRCam_F090W_opt | CandB_FFT_O3_sg1.10 | float64 | 5.75e-06 | 3.45e-06 | 3.33e-16 | 4.17e-06 | 8.87e-07 | 3.45e-18 | PASS |
| NIRCam_F090W_opt | CandB_FFT_O4_sg0.95 | float64 | 5.77e-06 | 3.45e-06 | 5.55e-16 | 3.79e-06 | 4.33e-07 | 8.63e-19 | PASS |
| NIRCam_F090W_opt | CandB_FFT_O3_sg0.95 | float32 | 1.32e-05 | 6.64e-06 | 1.92e-07 | 1.27e-05 | 6.77e-06 | 4.34e-09 | PASS |
| NIRCam_F090W_opt | CandB_CoreWing_r7-11_O3+O1 | float64 | 2.42e-03 | 7.39e-04 | 6.66e-16 | 1.47e-03 | 1.30e-05 | 1.12e-17 | FAIL |
| NIRCam_F277W_opt | CandA_iso_M34_gl3norm (M=34, opt_rms=0.030) | float64 | 1.19e-02 | 9.02e-03 | 1.12e-05 | 9.44e-03 | 1.09e-03 | 2.43e-17 | FAIL |
| NIRCam_F277W_opt | CandA_spikes_M94_gl3norm (M=94, opt_rms=0.020) | float64 | 4.50e-03 | 3.07e-03 | 1.32e-05 | 1.16e-02 | 4.29e-04 | 7.98e-18 | FAIL |
| NIRCam_F277W_opt | CandB_FFT_O3_sg0.75 | float64 | 1.61e-04 | 4.72e-04 | 2.22e-16 | 1.03e-04 | 1.84e-05 | 4.98e-18 | PASS |
| NIRCam_F277W_opt | CandB_FFT_O3_sg0.95 | float64 | 3.52e-05 | 2.46e-05 | 4.44e-16 | 9.06e-05 | 2.66e-06 | 1.99e-18 | PASS |
| NIRCam_F277W_opt | CandB_FFT_O3_sg1.10 | float64 | 3.52e-05 | 2.46e-05 | 5.55e-16 | 9.06e-05 | 2.60e-06 | 5.97e-18 | PASS |
| NIRCam_F277W_opt | CandB_FFT_O4_sg0.95 | float64 | 3.52e-05 | 2.46e-05 | 6.66e-16 | 9.09e-05 | 3.69e-06 | 2.99e-18 | PASS |
| NIRCam_F277W_opt | CandB_FFT_O3_sg0.95 | float32 | 3.52e-05 | 2.46e-05 | 2.59e-07 | 9.27e-05 | 2.67e-06 | 3.60e-09 | PASS |
| NIRCam_F277W_opt | CandB_CoreWing_r7-11_O3+O1 | float64 | 8.20e-04 | 4.53e-04 | 3.33e-16 | 2.19e-03 | 1.49e-05 | 1.69e-17 | FAIL |
| Ground_Moffat_3.5px | CandB_FFT_O3_sg0.95 | float64 | 1.57e-06 | 7.13e-06 | 4.44e-16 | 2.11e-05 | 4.63e-07 | 0.00e+00 | PASS |
| real_STPSF_NRCB1_F090W | CandB_FFT_O3_sg0.95 | float64 | 8.84e-06 | 8.26e-06 | 1.78e-05 | 5.29e-06 | 2.25e-06 | 5.27e-18 | FAIL |
| real_STPSF_NRCB5_F277W | CandB_FFT_O3_sg0.95 | float64 | 1.05e-05 | 3.16e-05 | 2.22e-16 | 1.03e-05 | 1.34e-06 | 8.78e-18 | PASS |
| real_WFC3IR_F160W | CandB_FFT_O3_sg0.95 | float64 | 5.52e-03 | 3.20e-03 | 4.44e-16 | 6.96e-04 | 6.90e-04 | 6.39e-19 | FAIL |

## 2. Cost Table (Forward & Transpose Apart vs `3.0 us/pixel/round` Budget)

| Scene | Candidate / Config | Pixels | Atoms | Fwd [ms] | Adj [ms] | Fwd [us/px] | Adj [us/px] | Round [us/px] | vs 3 us | Peak GPU [MB] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_2048_cluster | CandB_FFT_O3_sg0.95_full | 4,194,304 | 5,000 | 58.1 | 98.1 | 0.014 | 0.023 | **0.037** | 0.01x | 2436.3 |
| crowded_2048_LMC | CandB_FFT_O3_sg0.95_full | 4,194,304 | 100,000 | 195.8 | 249.0 | 0.047 | 0.059 | **0.106** | 0.04x | 2443.4 |
| sparse_2048_cluster | CandB_FFT_O3_sg0.95_tiled512 | 4,194,304 | 5,000 | 130.6 | 185.8 | 0.031 | 0.044 | **0.075** | 0.03x | 301.1 |
| crowded_2048_LMC | CandB_FFT_O3_sg0.95_tiled512 | 4,194,304 | 100,000 | 408.6 | 508.7 | 0.097 | 0.121 | **0.219** | 0.07x | 381.8 |
| sparse_2048_cluster | CandB_CoreWing_O3+O1_tiled512 | 4,194,304 | 5,000 | 117.5 | 157.9 | 0.028 | 0.038 | **0.066** | 0.02x | 395.3 |
| crowded_2048_LMC | CandB_CoreWing_O3+O1_tiled512 | 4,194,304 | 100,000 | 448.9 | 540.8 | 0.107 | 0.129 | **0.236** | 0.08x | 452.6 |
| sparse_2048_cluster | CandA_spikes_M64_gl3norm | 4,194,304 | 5,000 | 14826.9 | 14939.9 | 3.535 | 3.562 | **7.097** | 2.37x | 305.4 |
| real_STPSF_NRCB1_F090W_2048_100k | CandB_FFT_O3_sg0.95_full | 4,194,304 | 100,000 | 175.9 | 217.9 | 0.042 | 0.052 | **0.094** | 0.03x | 2154.6 |
| real_STPSF_NRCB5_F277W_2048_100k | CandB_FFT_O3_sg0.95_full | 4,194,304 | 100,000 | 175.9 | 218.0 | 0.042 | 0.052 | **0.094** | 0.03x | 2154.6 |
