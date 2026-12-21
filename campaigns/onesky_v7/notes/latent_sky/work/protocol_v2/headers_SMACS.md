# Header Audit Summary

Total exposures audited: **209**

| Instrument | Filter | Readout mode | BUNIT | Exposures | Visits | Exptime [s] | 2-read CR risk |
|---|---|---|---|---:|---:|---|---|
| NIRCAM | F090W | MEDIUM8/g8 | MJy/sr | 36 | 1 | 837.5 | no |
| NIRCAM | F150W | MEDIUM8/g8 | MJy/sr | 36 | 1 | 837.5 | no |
| NIRCAM | F200W | MEDIUM8/g8 | MJy/sr | 36 | 1 | 837.5 | no |
| NIRCAM | F277W | MEDIUM8/g8 | MJy/sr | 9 | 1 | 837.5 | no |
| NIRCAM | F356W | MEDIUM8/g8 | MJy/sr | 9 | 1 | 837.5 | no |
| NIRCAM | F444W | MEDIUM8/g8 | MJy/sr | 9 | 1 | 837.5 | no |
| WFC3 | F105W | SPARS10/ns8 | ELECTRONS/S | 1 | 1 | 62.9 | no |
| WFC3 | F105W | SPARS25/ns10 | ELECTRONS/S | 6 | 3 | 202.9 | no |
| WFC3 | F105W | SPARS25/ns12 | ELECTRONS/S | 2 | 1 | 252.9 | no |
| WFC3 | F105W | SPARS25/ns8 | ELECTRONS/S | 5 | 2 | 152.9 | no |
| WFC3 | F105W | SPARS50/ns10 | ELECTRONS/S | 2 | 2 | 402.9 | no |
| WFC3 | F105W | SPARS50/ns9 | ELECTRONS/S | 10 | 5 | 352.9 | no |
| WFC3 | F125W | SPARS25/ns10 | ELECTRONS/S | 1 | 1 | 202.9 | no |
| WFC3 | F125W | SPARS25/ns11 | ELECTRONS/S | 1 | 1 | 227.9 | no |
| WFC3 | F125W | SPARS25/ns9 | ELECTRONS/S | 2 | 2 | 177.9 | no |
| WFC3 | F125W | SPARS50/ns13 | ELECTRONS/S | 1 | 1 | 552.9 | no |
| WFC3 | F125W | SPARS50/ns14 | ELECTRONS/S | 1 | 1 | 602.9 | no |
| WFC3 | F125W | SPARS50/ns15 | ELECTRONS/S | 2 | 1 | 652.9 | no |
| WFC3 | F140W | SPARS25/ns10 | ELECTRONS/S | 7 | 4 | 202.9 | no |
| WFC3 | F140W | SPARS25/ns11 | ELECTRONS/S | 2 | 2 | 227.9 | no |
| WFC3 | F140W | SPARS25/ns9 | ELECTRONS/S | 3 | 3 | 177.9 | no |
| WFC3 | F140W | SPARS50/ns9 | ELECTRONS/S | 8 | 3 | 352.9 | no |
| WFC3 | F160W | SPARS50/ns12 | ELECTRONS/S | 3 | 2 | 502.9 | no |
| WFC3 | F160W | SPARS50/ns13 | ELECTRONS/S | 2 | 2 | 552.9 | no |
| WFC3 | F160W | SPARS50/ns14 | ELECTRONS/S | 1 | 1 | 602.9 | no |
| WFC3 | F160W | SPARS50/ns15 | ELECTRONS/S | 2 | 1 | 652.9 | no |
| WFC3 | F160W | STEP50/ns14 | ELECTRONS/S | 12 | 3 | 399.2 | no |

## Warnings

- NIRCAM/F090W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F150W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F200W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F277W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F356W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F444W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- WFC3/F105W mixes multiple readout modes: ['SPARS10/ns8', 'SPARS25/ns10', 'SPARS25/ns12', 'SPARS25/ns8', 'SPARS50/ns10', 'SPARS50/ns9'].
- WFC3/F125W mixes multiple readout modes: ['SPARS25/ns10', 'SPARS25/ns11', 'SPARS25/ns9', 'SPARS50/ns13', 'SPARS50/ns14', 'SPARS50/ns15'].
- WFC3/F140W mixes multiple readout modes: ['SPARS25/ns10', 'SPARS25/ns11', 'SPARS25/ns9', 'SPARS50/ns9'].
- WFC3/F160W mixes multiple readout modes: ['SPARS50/ns12', 'SPARS50/ns13', 'SPARS50/ns14', 'SPARS50/ns15', 'STEP50/ns14'].
