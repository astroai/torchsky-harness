"""Is what remains at bright pixels the blur of each exposure?  The held-out exposures of the box again, with a few blur numbers per exposure,
cross-fitted as the rest.  usage: box_blur_test.py SKY.pt OUTDIR THREADS MODES   (SKY.pt from box_picture.py; MODES: 0 none, 1 width, 3 also ellipticity, 5 also the wings)"""

import sys
from box_predict import *

if __name__ == "__main__":
    sky, out, th, modes = sys.argv[1:5]
    torch.set_num_threads(int(th))
    os.makedirs(out, exist_ok=True)
    Z = torch.load(sky)["sky"]
    for i, b in enumerate(("F277W", "F356W", "F444W")):
        for k in HELD[b]:
            r, m, sl, par = adjust(Z[i], b, k, int(modes))
            full = np.full((2048, 2048), np.nan, np.float32)
            full[sl] = m
            np.savez_compressed(f"{out}/{r}.npz", model=full, model_valid=np.isfinite(full))
            print(b, k, "gain-1, shift mas, blur numbers per half", par, flush=True)
