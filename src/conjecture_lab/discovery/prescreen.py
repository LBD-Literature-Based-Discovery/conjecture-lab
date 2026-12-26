"""Layer 0: pure-CPU, zero-token anomaly prescreener for FASTA, VIA-align TSV, and generic JSONL/CSV."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..models import AnomalyCandidate
from ..tools.info_theory import chargaff_pr2_violation, compressed_len, voss_fft_periodicity
from ..tools.rna import scan_inverted_repeats
from ..tools.sequence import (
    direct_repeat_density,
    gc_content,
    read_fasta,
    shannon_kmer_entropy,
    stop_codon_and_orf_stats,
)
from ..tools.structure import parse_via_align_tsv


def _robust_z(values: list[float]) -> np.ndarray:
    arr = np.array(values, dtype=float)
    if len(arr) < 3:
        return np.zeros_like(arr)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    std = mad if mad > 1e-6 else float(np.std(arr))
    if std <= 1e-6:
        return np.zeros_like(arr)
    return (arr - med) / std


def prescreen_fasta_windows(input_path: Path, params: dict[str, Any]) -> list[AnomalyCandidate]:
    win = int(params.get("window_bp", 4000))
    step = int(params.get("step_bp", 2000))
    min_contig = int(params.get("min_contig_bp", 1500))
    top_k = int(params.get("top_k", 100))
    weights = params.get("weights") or {}

    records: list[dict[str, Any]] = []
    for entry in read_fasta(input_path):
        seq = entry.sequence
        if len(seq) < min_contig:
            continue
        eff_win = min(win, len(seq))
        eff_step = min(step, max(200, eff_win // 2))
        contig_gc = gc_content(seq)
        bg_bytes = seq[:8000].encode("ascii", errors="ignore")
        c_bg = compressed_len(bg_bytes, codec="zlib")
        for start in range(0, max(1, len(seq) - eff_win + 1), eff_step):
            sub = seq[start : start + eff_win]
            w_gc = gc_content(sub)
            w_ent = shannon_kmer_entropy(sub, k=3)
            dr_dens, dr_cnt = direct_repeat_density(sub, k=10, min_occ=3)
            ir_hits = scan_inverted_repeats(sub, min_stem=7, min_loop=3, max_loop=35, max_hits=30)
            orf = stop_codon_and_orf_stats(sub)
            fft = voss_fft_periodicity(sub)
            pr2 = chargaff_pr2_violation(sub)
            wb = sub.encode("ascii", errors="ignore")
            cw = compressed_len(wb, codec="zlib")
            comp_ratio = cw / max(1, len(wb))
            cond_nov = (compressed_len(bg_bytes + wb, codec="zlib") - c_bg) / max(1, cw)
            records.append(
                {
                    "contig": entry.id,
                    "start": start,
                    "end": start + eff_win,
                    "seq": sub,
                    "gc": w_gc,
                    "gc_diff": abs(w_gc - contig_gc),
                    "entropy": w_ent,
                    "dr_dens": dr_dens,
                    "dr_cnt": dr_cnt,
                    "ir_cnt": float(len(ir_hits)),
                    "stop_rate": orf["stop_codon_rate"],
                    "longest_orf_bp": orf["longest_orf_bp"],
                    "short_orf_count": orf["short_orf_count"],
                    "snr_3bp": float(fft.get("snr_3bp") or 0.0),
                    "best_non3_period": int(fft.get("best_non3_period") or 0),
                    "best_non3_snr": float(fft.get("best_non3_snr") or 0.0),
                    "non3_to_3_ratio": float(fft.get("non3_to_3_ratio") or 0.0),
                    "pr2_bias": pr2["pr2_bias"],
                    "comp_ratio": comp_ratio,
                    "cond_novelty": cond_nov,
                }
            )

    if not records:
        return []

    z_gc = np.abs(_robust_z([r["gc_diff"] for r in records]))
    z_ent = np.abs(_robust_z([r["entropy"] for r in records]))
    z_dr = np.maximum(0.0, _robust_z([r["dr_dens"] for r in records]))
    z_ir = np.maximum(0.0, _robust_z([r["ir_cnt"] for r in records]))
    z_orf = np.abs(_robust_z([r["stop_rate"] for r in records]))
    z_fft = np.maximum(0.0, _robust_z([r["best_non3_snr"] for r in records]))
    z_comp = np.abs(_robust_z([r["comp_ratio"] for r in records]))
    z_pr2 = np.maximum(0.0, _robust_z([r["pr2_bias"] for r in records]))

    w_gc = float(weights.get("gc_shift", 0.22))
    w_ent = float(weights.get("kmer_entropy_shift", 0.12))
    w_dr = float(weights.get("direct_repeat_density", 0.22))
    w_ir = float(weights.get("inverted_repeat_density", 0.10))
    w_orf = float(weights.get("orf_anomaly", 0.08))
    w_fft = float(weights.get("non_triplet_fft", 0.14))
    w_comp = float(weights.get("compression_surprise", 0.08))
    w_pr2 = float(weights.get("pr2_violation", 0.04))

    cands: list[AnomalyCandidate] = []
    for i, r in enumerate(records):
        # Blend robust z-score with absolute repeat/FFT/compression boosts so tiny sandboxes rank hotspots cleanly.
        fft_boost = 0.15 * max(0.0, r["best_non3_snr"] - 4.0)
        raw_score = (
            w_gc * float(z_gc[i])
            + w_ent * float(z_ent[i])
            + w_dr * (float(z_dr[i]) + 20.0 * r["dr_dens"])
            + w_ir * (float(z_ir[i]) + 0.15 * r["ir_cnt"])
            + w_orf * float(z_orf[i])
            + w_fft * (float(z_fft[i]) + fft_boost)
            + w_comp * float(z_comp[i])
            + w_pr2 * float(z_pr2[i])
        )
        cands.append(
            AnomalyCandidate(
                candidate_id=f"{r['contig']}:{r['start']}-{r['end']}",
                source=str(input_path),
                mode="fasta_window",
                score=round(raw_score, 4),
                coords=f"{r['contig']}:{r['start']}..{r['end']}",
                features={
                    "gc": round(r["gc"], 4),
                    "gc_diff": round(r["gc_diff"], 4),
                    "entropy_3mer": round(r["entropy"], 3),
                    "direct_repeat_density": round(r["dr_dens"], 4),
                    "direct_repeat_distinct": r["dr_cnt"],
                    "inverted_repeat_count": int(r["ir_cnt"]),
                    "stop_codon_rate": r["stop_rate"],
                    "longest_orf_bp": int(r["longest_orf_bp"]),
                    "short_orf_count": int(r["short_orf_count"]),
                    "snr_3bp": r["snr_3bp"],
                    "best_non3_period": r["best_non3_period"],
                    "best_non3_snr": r["best_non3_snr"],
                    "non3_to_3_ratio": r["non3_to_3_ratio"],
                    "pr2_bias": r["pr2_bias"],
                    "zlib_comp_ratio": round(r["comp_ratio"], 4),
                    "cond_novelty": round(r["cond_novelty"], 4),
                },
                payload={
                    "contig": r["contig"],
                    "dna_preview": r["seq"][:2500],
                    "window_len": len(r["seq"]),
                },
            )
        )
    return sorted(cands, key=lambda c: -c.score)[:top_k]


def prescreen_via_align_tsv(input_path: Path, params: dict[str, Any]) -> list[AnomalyCandidate]:
    top_k = int(params.get("top_k", 100))
    max_id = float(params.get("max_identity_pct", 20.0))
    min_z = float(params.get("min_z", 6.0))
    min_spz = float(params.get("min_score_plus_z", 12.0))
    min_aligned = int(params.get("min_aligned_residues", 70))
    min_cover = float(params.get("min_cover_pct", 40.0))
    exclude_self = bool(params.get("exclude_self", True))

    rows = parse_via_align_tsv(input_path)
    cands: list[AnomalyCandidate] = []
    for r in rows:
        if exclude_self and r["query"] == r["target"]:
            continue
        ident = r["identity"] if r["identity"] is not None else 100.0
        z = r["z"] if r["z"] is not None else 0.0
        spz = r["score_plus_z"] if r["score_plus_z"] is not None else z
        if ident > max_id:
            continue
        if z < min_z and spz < min_spz:
            continue
        if r["aligned"] < min_aligned or r["cover"] < min_cover:
            continue
        # "Twilight-zone surprise": high structural similarity despite very low sequence identity.
        surprise = (spz if spz > 0 else z) * (1.0 + max(0.0, (25.0 - ident) / 25.0))
        cands.append(
            AnomalyCandidate(
                candidate_id=f"{r['query']}__{r['target']}",
                source=str(input_path),
                mode="via_align_tsv",
                score=round(surprise, 4),
                coords=f"{r['query']} <-> {r['target']}",
                features=r,
                payload={"pair": r},
            )
        )
    return sorted(cands, key=lambda c: -c.score)[:top_k]


def prescreen_tabular(input_path: Path, params: dict[str, Any]) -> list[AnomalyCandidate]:
    top_k = int(params.get("top_k", 50))
    id_field = str(params.get("id_field", "id"))
    num_fields: list[str] = list(params.get("numeric_fields") or [])
    text_fields: list[str] = list(params.get("text_fields") or [])

    rows: list[dict[str, Any]] = []
    if input_path.suffix.lower() == ".csv":
        with input_path.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                parsed: dict[str, Any] = {}
                for k, v in r.items():
                    try:
                        parsed[k] = float(v)  # type: ignore[arg-type]
                    except (TypeError, ValueError):
                        parsed[k] = v
                rows.append(parsed)
    else:
        for ln in input_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))

    if not rows:
        return []

    if not num_fields:
        num_fields = [
            k
            for k, v in rows[0].items()
            if k != id_field and isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
    if not text_fields:
        text_fields = [k for k in rows[0].keys() if k not in num_fields and k != id_field]

    log_fields: set[str] = set(params.get("log1p_fields") or [])
    z_matrix: dict[str, np.ndarray] = {}
    for col in num_fields:
        vals = [float(r.get(col, 0.0) or 0.0) for r in rows]
        if col in log_fields:
            vals = [float(np.log1p(max(0.0, v))) for v in vals]
        z_matrix[col] = np.abs(_robust_z(vals))

    cands: list[AnomalyCandidate] = []
    for i, r in enumerate(rows):
        per_col = {col: round(float(z_matrix[col][i]), 3) for col in num_fields}
        score = float(np.sqrt(sum(v * v for v in per_col.values()))) if per_col else 0.0
        cid = str(r.get(id_field) or f"row_{i}")
        cands.append(
            AnomalyCandidate(
                candidate_id=cid,
                source=str(input_path),
                mode="tabular_jsonl",
                score=round(score, 4),
                coords=cid,
                features={"abs_robust_z": per_col, "numeric_values": {c: r.get(c) for c in num_fields}},
                payload={k: r.get(k) for k in text_fields},
            )
        )
    return sorted(cands, key=lambda c: -c.score)[:top_k]


def run_prescreen(input_path: Path, profile: dict[str, Any]) -> list[AnomalyCandidate]:
    mode = str(profile.get("mode", "fasta_window"))
    params = profile.get("prescreen") or {}
    if mode == "fasta_window":
        return prescreen_fasta_windows(input_path, params)
    if mode == "via_align_tsv":
        return prescreen_via_align_tsv(input_path, params)
    if mode == "lightcurve_jsonl":
        from .lightcurve import screen_lightcurves
        return screen_lightcurves(input_path, params)
    if mode == "tabular_jsonl":
        return prescreen_tabular(input_path, params)
    raise ValueError(f"Unsupported prescreen mode: {mode}")
