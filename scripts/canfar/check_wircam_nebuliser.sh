#!/usr/bin/env bash
# One full detector for a cross-platform check of the installed CASU command.
set -euo pipefail
unset PYTHONPATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1
work=$(mktemp -d /scratch/psf-wircam-casu.XXXXXXXX)
cd "$work"
export PIXI_CACHE_DIR="$work/pixi-cache"
command -v nebuliser
sha256sum "$(command -v nebuliser)"
command -v pixi
echo '[workspace]
name="casu-wircam"
channels=["conda-forge"]
platforms=["linux-64"]' > pixi.toml
curl -fLsS --retry 2 --max-time 120 https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/1801935s.fits.fz -o frame.fits.fz
echo "9e1df8a20d055abd5b44d6cfc01657f72130ece5f295bf15ca3edb4387fcce03  frame.fits.fz" | sha256sum -c -
pixi run --manifest-path pixi.toml -- /opt/astroai/venv/improc/bin/python -c 'import torchfits,torch
x=torchfits.read_subset("frame.fits.fz",1,0,0,2048,2048).float()
m=(x>0)&(x<65535)
torchfits.write("input.fits",torch.where(m,x-7000,0))
torchfits.write("confidence.fits",m.short()*100)'
nebuliser input.fits confidence.fits output.fits 65 33 --takeout_sky --backmap=background.fits
pixi run --manifest-path pixi.toml -- /opt/astroai/venv/improc/bin/python -c 'import torchfits,numpy as np,hashlib
x=torchfits.read("input.fits")
z=torchfits.read("output.fits")
b=torchfits.read("background.fits")
h=torchfits.read_header("output.fits",hdu=0)
print("CASU",h.get("SOFTVERS"),h.get("NEBULSED"))
assert (z==x-b).all()
print("full-chip",hashlib.sha256(b.float().numpy().astype("<f4").tobytes()).hexdigest(),np.percentile(b.numpy(),[1,50,99]))'
