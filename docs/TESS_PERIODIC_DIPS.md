# CPU astronomy discovery profile: TESS periodic dips

This profile screens irregularly sampled, normalized stellar photometry for repeatable negative flux excursions. It extends the existing four-layer discovery runner with a distinct, offline CPU prescreen mode; it is not a planet detection or validation pipeline.

## Reproduce
```bash
conjecture-lab discover run --input data/samples/tess_pimen.jsonl \
  --profile tess_periodic_dips --offline --mode heuristic
pytest -q tests/test_lightcurve_profile.py
```

Input is JSONL, one object per target, with unique `id`, equal-length one-dimensional `time` (days) and `flux` arrays, optional `quality` numeric array (zero accepted), and optional `metadata`. Bad/nonfinite samples are dropped; duplicate good timestamps, mismatched arrays, duplicate IDs and invalid positive normalization are errors. Use detrended/calibrated photometry, one consistent time system and a sensible period range. Exposure uncertainties are not used as weights by this first implementation.

The prescreen uses a uniform frequency grid with at most half a phase bin of drift over the observed span. Each frequency is folded without requiring a uniform time series; binned circular box windows compare mean inside versus outside, using global median absolute deviation as a noise scale. A candidate must have multiple separately sampled cycles with dips at least 35% of the fitted depth, rather than a single deep event. `min_score` is an **uncalibrated ranking threshold**, not a false-alarm probability or significance in Gaussian sigma. Correlated noise, instrumental systematics, phase aliases and eclipsing binaries require separate checks. A trial cap prevents unbounded CPU use; narrow the period range or explicitly adjust the cap for longer baselines. The ranker is not exhaustive, has finite phase/time resolution, and can miss genuine variables or retain chance aliases; it is meant to prioritize candidates for follow-up. The offline investigator asks for astronomy-specific independent evidence.

## Public-data fixture and provenance

- Mission: NASA TESS; archive: MAST, STScI; Sector 1, TIC 261136679.
- Product: `tess2018206045859-s0001-0000000261136679-0120-s_lc.fits`
- Download: https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/tess2018206045859-s0001-0000000261136679-0120-s_lc.fits
- Source SHA-256: `1eecffff3afa7e8c4ad763b6907e62447bacf339968292d86be45acd9bf1d609`.
- MAST public-data policy: https://archive.stsci.edu/publishing/data-use (standard mission public data CC0). Credit NASA TESS, MAST/STScI; data attribution https://archive.stsci.edu/publishing/data-attributions.
- NASA Exoplanet Archive independently lists pi Men c as a known transiting planet with period 6.27 days: https://exoplanetarchive.ipac.caltech.edu/overview/TIC261136679. This is a known-object rediscovery, **not a new discovery**.

To regenerate the committed compact fixture, optionally install Astropy (not required by the screening code):
```bash
python -m pip install astropy
curl -fL 'https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:TESS/product/tess2018206045859-s0001-0000000261136679-0120-s_lc.fits' \
  -o tess2018206045859-s0001-0000000261136679-0120-s_lc.fits
python scripts/prepare_tess_lightcurve.py tess2018206045859-s0001-0000000261136679-0120-s_lc.fits data/samples/tess_pimen.jsonl
```

The converter uses PDCSAP_FLUX, retains QUALITY=0 finite data, bins by 20-minute time intervals (not row counts across gaps), normalizes by median, rounds values and adds a fixed-seed flux-permuted control retaining the original timestamps and flux distribution. This control is synthetic, not another observed star. Unit tests additionally cover synthetic injected dips at irregular cadence, quality masking, constant and single-event negatives, and invalid inputs. A permuted control can still yield a chance alias; this is explicitly not a false-positive calibration.

Measured local result at the defaults: 1,894 quality-filtered bins, 6,542 frequency trials, recovered period 6.26683 days, depth 296 ppm, duration 0.09792 days, five supported cycles, ranking score 29.94. The observed-flux permutation was not retained. On a synthetic irregular-cadence control sequence, a 2.85-day injection recovered 2.85123 days (score 78.55); the constant and one-event controls were not retained, while its shuffled replica generated a weaker chance alias (score 16.78). Thus the ranker demonstrably prioritizes the injection but cannot claim a calibrated precision or rejection rate.
