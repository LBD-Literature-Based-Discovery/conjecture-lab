"""CPU phase-binned periodic-dip screen for unevenly sampled photometry.

Ranking statistic only; not a false-alarm probability or planet confirmation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ..models import AnomalyCandidate


def screen_lightcurves(input_path: Path, params: dict[str, Any]) -> list[AnomalyCandidate]:
    bins = int(params.get("phase_bins", 128))
    pmin, pmax = float(params.get("min_period_days", 1)), float(params.get("max_period_days", 12))
    widths = sorted(set(int(x) for x in params.get("duration_bins", [1, 2, 3, 4, 5, 6])))
    min_events = int(params.get("min_events", 3))
    min_points = int(params.get("min_points_per_event", 2))
    min_score = float(params.get("min_score", 10))
    top_k = int(params.get("top_k", 50))
    trial_cap = int(params.get("max_trials", 20000))
    if not (16 <= bins <= 512 and 0 < pmin < pmax and widths and
            0 < min(widths) <= max(widths) < bins // 2 and
            min_events >= 2 and min_points >= 1 and min_score > 0 and top_k >= 0 and trial_cap >= 2):
        raise ValueError("Invalid light-curve screen configuration")
    results = []
    seen = set()
    for line in input_path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cid = str(row["id"])
        if not cid or cid in seen:
            raise ValueError(f"Missing or duplicate light-curve id: {cid!r}")
        seen.add(cid)
        t, f = [np.asarray(row[k], dtype=float) for k in ("time", "flux")]
        q = np.asarray(row.get("quality", np.zeros_like(t)), dtype=float)
        if t.ndim != 1 or t.shape != f.shape or t.shape != q.shape:
            raise ValueError(f"Time, flux and quality must be equal-length 1D arrays: {cid}")
        good = np.isfinite(t) & np.isfinite(f) & (q == 0)
        t, f = t[good], f[good]
        if len(t) < max(50, min_events * min_points):
            continue
        order = np.argsort(t)
        t, f = t[order], f[order]
        if np.any(np.diff(t) == 0):
            raise ValueError(f"Duplicate good timestamps: {cid}")
        median = np.median(f)
        if not np.isfinite(median) or median <= 0:
            raise ValueError(f"Flux median must be positive: {cid}")
        origin = t[0]
        t = t - origin
        span = t[-1]
        # Require enough baseline to resolve repeated events, not a lone dip.
        upper = min(pmax, span / (min_events - 1))
        if upper <= pmin:
            continue
        y = f / median - 1.0
        scatter = 1.4826 * np.median(np.abs(y - np.median(y)))
        if scatter <= np.finfo(float).eps:
            continue
        # Uniform frequency sampling: drift <= half a phase bin across span.
        ntrial = int(np.ceil((1 / pmin - 1 / upper) * 2 * bins * span)) + 1
        if ntrial > trial_cap:
            raise ValueError(f"{cid} needs {ntrial} frequency trials; narrow period range or raise max_trials")
        best = None
        best_score = min_score
        for freq in np.linspace(1 / upper, 1 / pmin, ntrial):
            phase = t * freq
            ix = np.minimum((np.mod(phase, 1) * bins).astype(int), bins - 1)
            n = np.bincount(ix, minlength=bins)
            s = np.bincount(ix, weights=y, minlength=bins)
            nc = np.r_[0, np.cumsum(np.tile(n, 2))]
            sc = np.r_[0, np.cumsum(np.tile(s, 2))]
            for w in widths:
                inside = nc[w:w + bins] - nc[:bins]
                total_in = sc[w:w + bins] - sc[:bins]
                outside = len(y) - inside
                valid = (inside >= min_events * min_points) & (outside >= 10)
                depth = np.zeros(bins)
                depth[valid] = (s.sum() - total_in[valid]) / outside[valid] - total_in[valid] / inside[valid]
                scores = depth / scatter * np.sqrt(inside * outside / len(y))
                j = int(np.argmax(scores))
                score = float(scores[j])
                if score <= best_score:
                    continue
                # Wrapped transit window with phase-cycle labels anchored at its start.
                shifted = phase - j / bins
                in_event = np.mod(shifted, 1) < w / bins
                _, inverse, counts = np.unique(np.floor(shifted[in_event]).astype(int),
                                                return_inverse=True, return_counts=True)
                cycle_means = np.bincount(inverse, weights=y[in_event]) / counts
                outside_mean = (s.sum() - total_in[j]) / outside[j]
                # A single large outlier/eclipse must not masquerade as several
                # observed dips merely because other cycle windows were sampled.
                supported = (counts >= min_points) & ((outside_mean - cycle_means) >= .35 * depth[j])
                events = int(np.sum(supported))
                if events < min_events:
                    continue
                best_score = score
                best = {"period_days": float(1 / freq), "depth_fraction": float(depth[j]),
                        "duration_days": float(w / bins / freq),
                        "epoch_days": float(origin + (j + w / 2) / bins / freq),
                        "observed_events": events, "sample_count": int(len(t)),
                        "in_event_samples": int(inside[j]), "robust_scatter": float(scatter),
                        "frequency_trials": ntrial}
        if best is not None:
            results.append(AnomalyCandidate(candidate_id=cid, source=str(input_path),
                mode="lightcurve_jsonl", score=best_score, coords=cid, features=best,
                payload={"metadata": row.get("metadata", {}),
                         "interpretation": "periodic-dip screening candidate; not a confirmed planet"}))
    return sorted(results, key=lambda c: (-c.score, c.candidate_id))[:top_k]
