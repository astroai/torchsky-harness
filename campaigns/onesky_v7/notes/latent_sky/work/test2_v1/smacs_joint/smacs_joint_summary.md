# Test 2 Summary — `smacs_joint`

## Stopping Certificates

| Run | Atoms | Exact points (C=0) | Rounds | Converged | Max trial excess | Min sqrt(Lambda) | GPU Wall [s] |
|---|---:|---:|---:|---|---:|---:|---:|
| `static_s1` | 0 | 0 | 2 | True | -inf | inf | 565.6 |
| `static_s2` | 0 | 0 | 2 | True | -inf | inf | 739.3 |
| `motion_s1` | 0 | 0 | 2 | True | -inf | inf | 592.6 |
| `motion_s2` | 0 | 0 | 2 | True | -inf | inf | 701.5 |
| `motion_arm2b` | 0 | 0 | 2 | True | -inf | inf | 573.7 |

## Protocol v2 Held-Out Tune — Instrument `NIRCAM_F277W` (`headline >=5`, rare-quarantined)

| Method | Mean LPD [nats/px] | Delta LPD vs coadd_ref | Reduced chi^2/dof | Expected chi^2/dof | Pull NMAD | Frac resid RMS |
|---|---:|---:|---:|---:|---:|---:|
| `coadd_ref` | 1.3560 | 0 (ref) | 4.5616 | 1.0000 ± 0.0015 | 0.9619 | 0.0865 |
| `static_s1` | -2662.2050 | -2663.5610 | 5332.2224 | 1.0000 ± 0.0015 | 5.3350 | 6.0980 |
| `static_s2` | -2662.2050 | -2663.5610 | 5332.2224 | 1.0000 ± 0.0015 | 5.3350 | 6.0980 |
| `motion_s1` | -2662.2050 | -2663.5610 | 5332.2224 | 1.0000 ± 0.0015 | 5.3350 | 6.0980 |
| `motion_s2` | -2662.2050 | -2663.5610 | 5332.2224 | 1.0000 ± 0.0015 | 5.3350 | 6.0980 |
| `motion_arm2b` | -2662.2050 | -2663.5610 | 5332.2224 | 1.0000 ± 0.0015 | 5.3350 | 6.0980 |

## Protocol v2 Held-Out Tune — Instrument `WFC3IR_F160W` (`headline >=5`, rare-quarantined)

| Method | Mean LPD [nats/px] | Delta LPD vs coadd_ref | Reduced chi^2/dof | Expected chi^2/dof | Pull NMAD | Frac resid RMS |
|---|---:|---:|---:|---:|---:|---:|
| `coadd_ref` | -32.2079 | 0 (ref) | 69.0762 | 1.0000 ± 0.0046 | 1.4167 | 0.2530 |
| `static_s1` | -1870653.6832 | -1870621.4753 | 3741312.6898 | 1.0000 ± 0.0046 | 6.0610 | 285.2948 |
| `static_s2` | -1870653.6832 | -1870621.4753 | 3741312.6898 | 1.0000 ± 0.0046 | 6.0610 | 285.2948 |
| `motion_s1` | -1870653.6832 | -1870621.4753 | 3741312.6898 | 1.0000 ± 0.0046 | 6.0610 | 285.2948 |
| `motion_s2` | -1870653.6832 | -1870621.4753 | 3741312.6898 | 1.0000 ± 0.0046 | 6.0610 | 285.2948 |
| `motion_arm2b` | -1870653.6832 | -1870621.4753 | 3741312.6898 | 1.0000 ± 0.0046 | 6.0610 | 285.2948 |

