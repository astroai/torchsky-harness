# Test 1 (`(F6)` Calculus) — Accuracy Gate & Cost Report

Mode: `cpu-smoke` · Device: `cpu` · PyTorch `2.14.1`

## 1. Accuracy & Section 2.4 Gate Table

| PSF | Candidate / Config | dtype | Pt max err/peak | Multi-scale err/peak | Flux spread | Centroid err [px] | 3x3 enc err | Adjoint rel err | Gate (<=1e-3) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| NIRCam_F090W_opt | CandA_iso_M34_gl3norm (M=34, opt_rms=0.029) | float64 | 6.82e-03 | 3.69e-03 | 2.85e-06 | 1.67e-02 | 5.45e-04 | 3.23e-17 | FAIL |
| NIRCam_F090W_opt | CandA_spikes_M94_gl3norm (M=94, opt_rms=0.027) | float64 | 6.18e-03 | 3.14e-03 | 2.35e-06 | 1.14e-02 | 6.88e-04 | 6.85e-18 | FAIL |
| NIRCam_F090W_opt | CandB_FFT_O3_sg0.75 | float64 | 5.34e-04 | 5.65e-04 | 4.44e-16 | 1.08e-04 | 1.02e-04 | 3.45e-18 | PASS |
| NIRCam_F090W_opt | CandB_FFT_O3_sg0.95 | float64 | 1.30e-05 | 1.33e-05 | 5.55e-16 | 1.21e-05 | 6.69e-06 | 8.63e-19 | PASS |
| NIRCam_F090W_opt | CandB_FFT_O3_sg1.10 | float64 | 5.75e-06 | 3.45e-06 | 5.55e-16 | 4.17e-06 | 8.87e-07 | 1.73e-18 | PASS |
| NIRCam_F090W_opt | CandB_FFT_O4_sg0.95 | float64 | 5.77e-06 | 3.45e-06 | 4.44e-16 | 3.79e-06 | 4.33e-07 | 3.45e-18 | PASS |
| NIRCam_F090W_opt | CandB_FFT_O3_sg0.95 | float32 | 1.30e-05 | 6.64e-06 | 1.63e-07 | 1.30e-05 | 6.76e-06 | 4.34e-09 | PASS |
| NIRCam_F090W_opt | CandB_CoreWing_r7-11_O3+O1 | float64 | 2.42e-03 | 7.39e-04 | 5.55e-16 | 1.47e-03 | 1.30e-05 | 5.18e-18 | FAIL |
| NIRCam_F277W_opt | CandA_iso_M34_gl3norm (M=34, opt_rms=0.030) | float64 | 1.19e-02 | 9.02e-03 | 1.12e-05 | 9.44e-03 | 1.09e-03 | 3.04e-17 | FAIL |
| NIRCam_F277W_opt | CandA_spikes_M94_gl3norm (M=94, opt_rms=0.020) | float64 | 4.50e-03 | 3.07e-03 | 1.32e-05 | 1.16e-02 | 4.29e-04 | 1.89e-17 | FAIL |
| NIRCam_F277W_opt | CandB_FFT_O3_sg0.75 | float64 | 1.61e-04 | 4.72e-04 | 3.33e-16 | 1.03e-04 | 1.84e-05 | 1.99e-18 | PASS |
| NIRCam_F277W_opt | CandB_FFT_O3_sg0.95 | float64 | 3.52e-05 | 2.46e-05 | 5.55e-16 | 9.06e-05 | 2.66e-06 | 1.99e-18 | PASS |
| NIRCam_F277W_opt | CandB_FFT_O3_sg1.10 | float64 | 3.52e-05 | 2.46e-05 | 6.66e-16 | 9.06e-05 | 2.60e-06 | 5.97e-18 | PASS |
| NIRCam_F277W_opt | CandB_FFT_O4_sg0.95 | float64 | 3.52e-05 | 2.46e-05 | 3.33e-16 | 9.09e-05 | 3.69e-06 | 0.00e+00 | PASS |
| NIRCam_F277W_opt | CandB_FFT_O3_sg0.95 | float32 | 3.52e-05 | 2.46e-05 | 7.16e-08 | 9.27e-05 | 2.71e-06 | 0.00e+00 | PASS |
| NIRCam_F277W_opt | CandB_CoreWing_r7-11_O3+O1 | float64 | 8.20e-04 | 4.53e-04 | 4.44e-16 | 2.19e-03 | 1.49e-05 | 9.95e-19 | FAIL |
| Ground_Moffat_3.5px | CandB_FFT_O3_sg0.95 | float64 | 1.57e-06 | 7.13e-06 | 6.66e-16 | 2.11e-05 | 4.63e-07 | 1.98e-18 | PASS |

## 2. Cost Table (Forward & Transpose Apart vs `3.0 us/pixel/round` Budget)

| Scene | Candidate / Config | Pixels | Atoms | Fwd [ms] | Adj [ms] | Fwd [us/px] | Adj [us/px] | Round [us/px] | vs 3 us | Peak GPU [MB] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse_512 | CandB_FFT_O3_sg0.95_full | 262,144 | 1,000 | 130.6 | 143.6 | 0.498 | 0.548 | **1.046** | 0.35x | — |
| sparse_512 | CandB_FFT_O3_sg0.95_tiled512 | 262,144 | 1,000 | 184.9 | 201.8 | 0.705 | 0.770 | **1.475** | 0.49x | — |
| sparse_512 | CandB_CoreWing_O3+O1_tiled512 | 262,144 | 1,000 | 154.0 | 163.2 | 0.587 | 0.623 | **1.210** | 0.40x | — |
| sparse_512 | CandA_spikes_M64_gl3norm | 262,144 | 1,000 | 51295.9 | 52907.7 | 195.678 | 201.827 | **397.505** | 132.50x | — |
| crowded_512 | CandB_FFT_O3_sg0.95_full | 262,144 | 10,000 | 362.8 | 356.3 | 1.384 | 1.359 | **2.743** | 0.91x | — |
| crowded_512 | CandB_FFT_O3_sg0.95_tiled512 | 262,144 | 10,000 | 550.3 | 554.8 | 2.099 | 2.116 | **4.216** | 1.41x | — |
| crowded_512 | CandB_CoreWing_O3+O1_tiled512 | 262,144 | 10,000 | 487.2 | 487.0 | 1.859 | 1.858 | **3.716** | 1.24x | — |
