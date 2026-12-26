#!/usr/bin/env python3
"""Convert a public TESS calibrated light-curve FITS product into a JSONL fixture.

Requires optional astropy only for the conversion. Screening uses NumPy.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fits", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cadences-per-bin", type=int, default=10)
    a = p.parse_args()
    if a.cadences_per_bin < 1:
        p.error("cadences-per-bin must be positive")
    with fits.open(a.fits) as h:
        tic = int(h[0].header["TICID"])
        d = h[1].data
        t = np.asarray(d["TIME"], float)
        f = np.asarray(d["PDCSAP_FLUX"], float)
        q = np.asarray(d["QUALITY"])
    good = np.isfinite(t) & np.isfinite(f) & (q == 0)
    t, f = t[good], f[good]
    order = np.argsort(t)
    t, f = t[order], f[order]
    # Bin by time, not by row count: cannot bridge gaps or bad cadences.
    width = a.cadences_per_bin * 2 / (24 * 60)
    index = np.floor((t - t[0]) / width).astype(int)
    _, inv = np.unique(index, return_inverse=True)
    n = np.bincount(inv)
    t = np.bincount(inv, weights=t) / n
    f = np.bincount(inv, weights=f) / n
    # Round deterministically while retaining sub-second times and ppm flux.
    t = np.round(t, 7)
    f = np.round(f / np.median(f), 7)
    source = {"mission": "NASA TESS", "archive": "MAST", "product": a.fits.name,
              "fits_sha256": hashlib.sha256(a.fits.read_bytes()).hexdigest(),
              "conversion": "PDCSAP_FLUX, QUALITY=0, time-binned means, median normalization"}
    real = {"id": f"TIC{tic}", "time": t.tolist(), "flux": f.tolist(),
            "metadata": source}
    # Fixed order reversal does not destroy periodicity; permute flux with a
    # seeded NumPy generator instead to retain marginal distribution and cadence.
    rng = np.random.default_rng(2718)
    control = {"id": "permuted_control", "time": t.tolist(),
               "flux": rng.permutation(f).tolist(),
               "metadata": {**source, "control": "synthetic flux permutation; not another observed star"}}
    a.out.write_text("\n".join(json.dumps(row, separators=(",", ":")) for row in (real, control)) + "\n")


if __name__ == "__main__":
    main()
