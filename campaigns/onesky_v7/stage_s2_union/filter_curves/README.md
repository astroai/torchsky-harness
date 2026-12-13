# Measured broadband throughputs

System throughputs (photon-to-electron conversion efficiency per photon: filter, optics, telescope and
detector QE) of the JWST filters used by the Stage S2 SMACS fits. Wavelengths in Angstrom, two columns.
Read with `torchsky.filter_profiles.bandpass_from_transmission_file` by
`spherex_joint_operator.build_broadband_bandpass_set(curve_dir=...)`.

| File | Source |
|---|---|
| `jwst_f090w.par` ... `jwst_f444w.par` | NIRCam `nrc_plus_ote` throughputs v7, January 2025 (post-flight), JWST User Documentation |
| `jwst_f1000w.par` | MIRI end-to-end throughput per photon (ETC 4.0), JWST User Documentation |

Copied on 4 Dec 2026 from the `sedpy` package (MIT licence),
`https://github.com/bd-j/sedpy/tree/main/sedpy/data/filters`, which tabulates the STScI curves unchanged
(each file keeps its original header).
