# Header Audit Summary

Total exposures audited: **1032**

| Instrument | Filter | Readout mode | BUNIT | Exposures | Visits | Exptime [s] | 2-read CR risk |
|---|---|---|---|---:|---:|---|---|
| NIRCAM | F090W | RAPID/g2 | MJy/sr | 88 | 3 | 21.5 | YES |
| NIRCAM | F150W | BRIGHT1/g5 | MJy/sr | 256 | 16 | 96.6 | no |
| NIRCAM | F150W | RAPID/g2 | MJy/sr | 104 | 4 | 21.5 | YES |
| NIRCAM | F200W | BRIGHT1/g5 | MJy/sr | 256 | 16 | 96.6 | no |
| NIRCAM | F200W | RAPID/g2 | MJy/sr | 96 | 4 | 21.5 | YES |
| NIRCAM | F277W | BRIGHT1/g5 | MJy/sr | 64 | 16 | 96.6 | no |
| NIRCAM | F277W | RAPID/g2 | MJy/sr | 26 | 4 | 21.5 | YES |
| NIRCAM | F356W | BRIGHT1/g5 | MJy/sr | 64 | 16 | 96.6 | no |
| NIRCAM | F356W | RAPID/g2 | MJy/sr | 24 | 4 | 21.5 | YES |
| NIRCAM | F444W | BRIGHT1/g5 | MJy/sr | 32 | 8 | 96.6 | no |
| NIRCAM | F444W | RAPID/g2 | MJy/sr | 22 | 3 | 21.5 | YES |

## Warnings

- NIRCAM/F090W has 88 exposures in RAPID/g2 (<=2 groups: unflagged cosmic-ray hits expected; stratify splits and enable rare-event quarantine).
- NIRCAM/F090W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F150W has 104 exposures in RAPID/g2 (<=2 groups: unflagged cosmic-ray hits expected; stratify splits and enable rare-event quarantine).
- NIRCAM/F150W mixes multiple readout modes: ['BRIGHT1/g5', 'RAPID/g2'].
- NIRCAM/F150W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F200W has 96 exposures in RAPID/g2 (<=2 groups: unflagged cosmic-ray hits expected; stratify splits and enable rare-event quarantine).
- NIRCAM/F200W mixes multiple readout modes: ['BRIGHT1/g5', 'RAPID/g2'].
- NIRCAM/F200W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F277W has 26 exposures in RAPID/g2 (<=2 groups: unflagged cosmic-ray hits expected; stratify splits and enable rare-event quarantine).
- NIRCAM/F277W mixes multiple readout modes: ['BRIGHT1/g5', 'RAPID/g2'].
- NIRCAM/F277W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F356W has 24 exposures in RAPID/g2 (<=2 groups: unflagged cosmic-ray hits expected; stratify splits and enable rare-event quarantine).
- NIRCAM/F356W mixes multiple readout modes: ['BRIGHT1/g5', 'RAPID/g2'].
- NIRCAM/F356W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
- NIRCAM/F444W has 22 exposures in RAPID/g2 (<=2 groups: unflagged cosmic-ray hits expected; stratify splits and enable rare-event quarantine).
- NIRCAM/F444W mixes multiple readout modes: ['BRIGHT1/g5', 'RAPID/g2'].
- NIRCAM/F444W uses surface-brightness units (MJy/sr): account for pixel solid angle Omega_pix (PIXAR_SR / WCS Jacobian) so pixel area is not double-counted.
