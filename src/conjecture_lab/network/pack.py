"""Pack local audit/red-team artifacts into a signed-hash Receipt JSON and open a PR."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Literal

from .. import __version__
from .registry import load_registry
from .schema import TASK_SPECS, ArtifactRef, Receipt, TaskType
from .verify import is_reference_receipt, load_all_receipts, verify_receipt_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_metrics_from_file(path: Path, task_type: TaskType) -> dict[str, Any]:
    """Auto-extract standard metrics from `report.json` or `redteam_summary.tsv`."""
    if path.suffix.lower() == ".tsv":
        with path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        if not rows:
            return {}
        r = rows[0]
        out: dict[str, Any] = {}
        for k in ("z_fwd", "z_rev_pair", "z_mir_pair", "delta_z_pair", "delta_z_global", "identity", "rmsd"):
            v = (r.get(k) or "").strip()
            if v and v != "-" and v != "None":
                try:
                    out[k] = float(v)
                except ValueError:
                    pass
        if r.get("target"):
            out["top_target"] = r["target"]
        if r.get("verdict"):
            out["redteam_verdict"] = r["verdict"]
        return out

    data = json.loads(path.read_text(encoding="utf-8"))
    if "gates" not in data:
        return data if isinstance(data, dict) else {}

    by_gate = {int(g["gate"]): g for g in data.get("gates") or []}
    if task_type == "T1_lit_audit" and 1 in by_gate:
        m = by_gate[1].get("metrics") or {}
        return {
            "strict_hits": int(m.get("strict_hits") or 0),
            "broad_hits": int(m.get("broad_hits") or 0),
            "engine": m.get("engine") or "unknown",
        }
    if task_type == "T2_sra_contam" and 2 in by_gate:
        m = by_gate[2].get("metrics") or {}
        return {k: m[k] for k in ("max_gc_zscore", "global_gc", "ambiguous_frac", "half_tetranuc_cosine") if k in m}
    if task_type == "T3_dnds_phylo" and 3 in by_gate:
        m = by_gate[3].get("metrics") or {}
        out = {"independent_projects": int(m.get("independent_project_count") or 0)}
        for field in ("candidate_bioproject_count", "candidate_biosample_count", "evidence_scope"):
            if field in m:
                out[field] = m[field]
        dnds = (m.get("dnds") or {}).get("dN_dS")
        if dnds is not None:
            out["dN_dS"] = float(dnds)
        return out
    if task_type == "T4_boltz2_fold" and 4 in by_gate:
        ext = (by_gate[4].get("metrics") or {}).get("external_metrics") or {}
        return {k: float(ext[k]) for k in ("iptm", "plddt") if k in ext}
    if task_type == "T5_via_decoy" and 5 in by_gate:
        best = ((by_gate[5].get("metrics") or {}).get("reverse_decoy") or {}).get("best_hit") or {}
        return {k: best[k] for k in ("z_fwd", "z_rev_pair", "z_mir_pair", "delta_z_pair", "target", "verdict") if k in best}
    if task_type == "T6_ala_md" and 6 in by_gate:
        m = by_gate[6].get("metrics") or {}
        return {k: float(m[k]) for k in ("ddg", "wt_affinity_kcal", "mut_affinity_kcal") if k in m}
    return {}


def extract_parameters_from_file(path: Path, task_type: TaskType) -> dict[str, Any]:
    """Auto-extract provenance parameters (e.g. literature queries & top hits) from `report.json`."""
    if path.suffix.lower() != ".json":
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(data, dict) or "gates" not in data:
        return {}

    by_gate = {int(g["gate"]): g for g in data.get("gates") or [] if isinstance(g, dict) and "gate" in g}
    if task_type == "T1_lit_audit" and 1 in by_gate:
        m = by_gate[1].get("metrics") or {}
        params: dict[str, Any] = {}
        for field in ("strict_query", "broad_query", "engine"):
            val = m.get(field)
            if isinstance(val, str) and val.strip():
                params[field] = val.strip()
        if m.get("offline") is True:
            params["offline"] = True
        papers = m.get("papers") or []
        if isinstance(papers, list) and papers:
            rep_works: list[dict[str, str]] = []
            for item in papers[:5]:
                if not isinstance(item, dict):
                    continue
                entry = {
                    k: str(item.get(k) or "").strip()
                    for k in ("id", "year", "title", "journal", "doi", "source")
                    if str(item.get(k) or "").strip()
                }
                if entry:
                    rep_works.append(entry)
            if rep_works:
                params["representative_works"] = rep_works
        return params
    return {}


def detect_github_user() -> str:
    if shutil.which("gh"):
        proc = subprocess.run(["gh", "api", "user", "-q", ".login"], capture_output=True, text=True)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    proc = subprocess.run(["git", "config", "--get", "user.name"], capture_output=True, text=True)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def pack_receipt(
    network_dir: Path,
    task_id: str,
    contributor: str,
    verdict: Literal["SUPPORT", "REFUTE", "INCONCLUSIVE"] = "INCONCLUSIVE",
    kind: Literal["initial", "replication", "dispute"] | None = None,
    metrics: dict[str, Any] | None = None,
    parameters: dict[str, Any] | None = None,
    from_file: Path | None = None,
    artifact_paths: list[Path] | None = None,
    artifact_urls: list[str] | None = None,
    orcid: str = "",
    display_name: str = "",
    affiliation: str = "",
    hardware_used: str = "",
    notes: str = "",
    credit_roles: list[str] | None = None,
) -> tuple[Path, Receipt]:
    reg = {t.task_id: t for t in load_registry(network_dir / "registry.jsonl")}
    task = reg.get(task_id)
    if task is None:
        raise ValueError(f"Unknown task_id `{task_id}`. Run `conjecture-lab net next` to see valid IDs.")

    handle = contributor.strip().lstrip("@")
    merged_metrics: dict[str, Any] = {}
    merged_parameters: dict[str, Any] = {}
    if from_file is not None:
        merged_metrics.update(extract_metrics_from_file(from_file, task.task_type))
        merged_parameters.update(extract_parameters_from_file(from_file, task.task_type))
    if metrics:
        merged_metrics.update(metrics)
    if parameters:
        merged_parameters.update(parameters)

    artifacts: list[ArtifactRef] = []
    urls = list(artifact_urls or [])
    for idx, ap in enumerate(artifact_paths or []):
        if not ap.exists():
            raise FileNotFoundError(f"Artifact file not found: {ap}")
        artifacts.append(
            ArtifactRef(
                filename=ap.name,
                sha256=sha256_file(ap),
                size_bytes=ap.stat().st_size,
                url=urls[idx] if idx < len(urls) else "",
                kind=ap.suffix.lstrip(".") or "file",
            )
        )

    # Auto-infer initial vs replication if caller didn't specify
    eff_kind = kind
    if eff_kind is None:
        existing_dir = network_dir / "receipts" / task_id
        others = (
            [p for p in existing_dir.glob("*.json")
             if p.stem.lower() != handle.lower()
             and is_reference_receipt(Receipt.model_validate_json(p.read_text(encoding="utf-8")))]
            if existing_dir.exists()
            else []
        )
        eff_kind = "replication" if others else "initial"

    rec = Receipt(
        task_id=task.task_id,
        conjecture_id=task.conjecture_id,
        task_type=task.task_type,
        contributor=handle,
        display_name=display_name or handle,
        orcid=orcid,
        affiliation=affiliation,
        credit_roles=credit_roles or list(TASK_SPECS[task.task_type]["default_credit"]),
        kind=eff_kind,
        verdict=verdict,
        metrics=merged_metrics,
        parameters=merged_parameters,
        tool_versions={"conjecture_lab": __version__},
        hardware_used=hardware_used,
        artifacts=artifacts,
        notes=notes,
    )
    out_path = network_dir / "receipts" / task_id / f"{handle}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rec.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out_path, rec


def submit_receipt_pr(
    root_dir: Path,
    task_id: str,
    contributor: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    handle = contributor.strip().lstrip("@")
    net_dir = root_dir / "network"
    rpath = net_dir / "receipts" / task_id / f"{handle}.json"
    if not rpath.exists():
        raise FileNotFoundError(f"Receipt not found: {rpath}. Run `conjecture-lab net pack` first.")

    reg = {t.task_id: t for t in load_registry(net_dir / "registry.jsonl")}
    priors = [r for _, r in load_all_receipts(net_dir / "receipts") if r.task_id == task_id]
    vr = verify_receipt_file(rpath, reg, priors)
    if not vr.ok:
        raise ValueError("Receipt failed local verification:\n- " + "\n- ".join(vr.errors))

    branch = f"receipt/{task_id}/{handle}"
    rel = str(rpath.relative_to(root_dir))
    title = f"receipt({task_id}): {vr.relation} by @{handle}"
    body = (
        f"## Network Receipt Submission\n\n"
        f"- **Task ID**: `{task_id}`\n"
        f"- **Contributor**: `@{handle}`\n"
        f"- **Relation**: `{vr.relation}`\n"
        f"- **Verdict**: `{vr.receipt.verdict if vr.receipt else ''}`\n"
        f"- **License**: `CC-BY-4.0` (per `CHARTER.md`)\n"
    )
    commands = [
        f"git checkout -b {branch}",
        f"git add {rel}",
        f'git commit -m "{title}"',
        f"git push -u origin {branch}",
        f'gh pr create --title "{title}" --body-file -',
    ]
    if dry_run or not shutil.which("gh"):
        return {"submitted": False, "dry_run": True, "branch": branch, "receipt": rel, "commands": commands}

    subprocess.run(["git", "checkout", "-B", branch], cwd=root_dir, check=True)
    subprocess.run(["git", "add", rel], cwd=root_dir, check=True)
    subprocess.run(["git", "commit", "-m", title], cwd=root_dir, check=True)
    subprocess.run(["git", "push", "-u", "origin", branch], cwd=root_dir, check=True)
    proc = subprocess.run(
        ["gh", "pr", "create", "--title", title, "--body", body],
        cwd=root_dir,
        capture_output=True,
        text=True,
        check=True,
    )
    return {"submitted": True, "branch": branch, "receipt": rel, "pr_url": proc.stdout.strip()}
