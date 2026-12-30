"""Sync and fetch public catalog entries from conjectures.claude.com."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any, Callable

import httpx

from .config import AppConfig
from .db import LabDB
from .models import AuditInput, ConjectureRecord


def parse_index_payload(payload: dict[str, Any], base_url: str) -> list[ConjectureRecord]:
    collections = {
        str(c.get("id")): (c.get("body") or {}).get("address", "genome-gazing")
        for c in payload.get("collections", [])
    }
    records: list[ConjectureRecord] = []
    for item in payload.get("conjectures", []):
        cid = str(item.get("id", ""))
        coll_id = str(item.get("collection", "1"))
        addr = collections.get(coll_id, "genome-gazing")
        card = item.get("card") or {}
        records.append(
            ConjectureRecord(
                id=cid,
                title=item.get("title", ""),
                section=item.get("section", ""),
                collection=coll_id,
                status=item.get("status", "conjecture"),
                current_version=int(item.get("current_version", 1) or 1),
                first_released_at=item.get("first_released_at"),
                topics=[str(t) for t in item.get("topics") or []],
                short_title=card.get("short", ""),
                summary=card.get("text", ""),
                url=f"{base_url.rstrip('/')}/{addr}/{cid}",
                raw_json=item,
            )
        )
    return records


def sync_catalog(cfg: AppConfig, db: LabDB, local_index: Path | None = None) -> tuple[int, Path]:
    cfg.ensure_dirs()
    out_file = cfg.paths.catalog_dir / "index.json"
    if local_index is not None:
        payload = json.loads(local_index.read_text(encoding="utf-8"))
        out_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    else:
        url = cfg.catalog_base_url.rstrip("/") + cfg.catalog_index_path
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(url)
            resp.raise_for_status()
            payload = resp.json()
        out_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    records = parse_index_payload(payload, cfg.catalog_base_url)
    n = db.upsert_conjectures(records)
    return n, out_file


def fetch_conjecture_detail(
    cfg: AppConfig,
    record: ConjectureRecord,
    offline: bool = False,
) -> dict[str, Any]:
    cache_path = cfg.paths.catalog_dir / f"c_{record.id}_v{record.current_version}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))
    if offline:
        return {}
    versions = record.raw_json.get("versions") or []
    rel_path = ""
    if versions:
        rel_path = str(versions[-1].get("path") or "")
    if not rel_path:
        rel_path = f"c/{record.id}/v{record.current_version}/page.json"
    url = f"{cfg.catalog_base_url.rstrip('/')}/data/{rel_path.lstrip('/')}"
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        data = resp.json()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def detail_cache_path(cfg: AppConfig, record: ConjectureRecord) -> Path:
    return cfg.paths.catalog_dir / f"c_{record.id}_v{record.current_version}.json"


def detail_url(cfg: AppConfig, record: ConjectureRecord) -> str:
    versions = record.raw_json.get("versions") or []
    rel_path = str(versions[-1].get("path") or "") if versions else ""
    if not rel_path:
        rel_path = f"c/{record.id}/v{record.current_version}/page.json"
    return f"{cfg.catalog_base_url.rstrip('/')}/data/{rel_path.lstrip('/')}"


def sync_all_details(
    cfg: AppConfig,
    db: LabDB,
    concurrency: int = 6,
    limit: int | None = None,
    force: bool = False,
    timeout: float = 30.0,
    on_progress: Callable[[int, int, str, str], None] | None = None,
) -> dict[str, Any]:
    """Politely fetch and cache all conjecture page.json files with bounded concurrency and resume."""
    cfg.ensure_dirs()
    records = db.query_conjectures(limit=limit or 2000)
    total = len(records)
    if total == 0:
        return {"total": 0, "downloaded": 0, "skipped_cached": 0, "failed": 0, "errors": []}

    async def _run() -> dict[str, Any]:
        sem = asyncio.Semaphore(max(1, min(16, concurrency)))
        stats = {"total": total, "downloaded": 0, "skipped_cached": 0, "failed": 0, "errors": []}
        done = 0
        headers = {"User-Agent": f"conjecture-lab/0.4 (+https://github.com/{cfg.org.repo_slug})"}
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers=headers) as client:
            async def _fetch_one(rec: ConjectureRecord) -> None:
                nonlocal done
                cp = detail_cache_path(cfg, rec)
                if cp.exists() and not force:
                    stats["skipped_cached"] += 1
                    done += 1
                    if on_progress:
                        on_progress(done, total, rec.id, "cached")
                    return
                url = detail_url(cfg, rec)
                async with sem:
                    last_err = ""
                    for attempt in range(3):
                        try:
                            resp = await client.get(url)
                            resp.raise_for_status()
                            cp.write_bytes(resp.content)
                            stats["downloaded"] += 1
                            done += 1
                            if on_progress:
                                on_progress(done, total, rec.id, "ok")
                            return
                        except Exception as exc:
                            last_err = str(exc)
                            if attempt < 2:
                                await asyncio.sleep(1.0 * (attempt + 1))
                    stats["failed"] += 1
                    stats["errors"].append({"id": rec.id, "url": url, "error": last_err})
                    done += 1
                    if on_progress:
                        on_progress(done, total, rec.id, "fail")

            await asyncio.gather(*(_fetch_one(r) for r in records))
        return stats

    return asyncio.run(_run())


_ACC_PATTERN = re.compile(
    r"\b(?:GCA_\d+\.\d+|GCF_\d+\.\d+|SRR\d+|ERR\d+|DRR\d+|PRJ[NED][A-Z]\d+|"
    r"(?:SAMN|SAMD|SAMEA|SAME)\d+|WP_\d+\.\d+|NP_\d+\.\d+|XP_\d+\.\d+|YP_\d+\.\d+|"
    r"NC_\d+\.\d+|NZ_[A-Z0-9]+\.\d+|AF-[A-Z0-9]+-F1|[A-Z]{2,3}\d{5,8}\.\d+)\b"
)


def extract_accessions(text: str) -> list[str]:
    return sorted(set(_ACC_PATTERN.findall(text)))


def extract_plain_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        return "\n".join(extract_plain_text(x) for x in obj)
    if isinstance(obj, dict):
        return "\n".join(extract_plain_text(v) for k, v in obj.items() if k not in {"sha256"})
    return ""


_ITALIC_TAXON = re.compile(r"(?<!\*)\*([A-Z][a-z]{3,28}(?:\s+[a-z]{3,24})?)\*(?!\*)")
_NON_TAXON_ITALICS = {
    "background",
    "being tested",
    "caveat",
    "caveats",
    "claim",
    "conclusion",
    "data",
    "evidence",
    "experimentally supported",
    "input",
    "inputs",
    "method",
    "methods",
    "note",
    "notes",
    "outcome",
    "output",
    "outputs",
    "overview",
    "result",
    "results",
    "status",
    "summary",
    "tested",
}


def extract_detail_metadata(detail: dict[str, Any] | None) -> dict[str, Any]:
    if not detail:
        return {"outcome": "", "related_ids": [], "taxa": [], "files": []}
    body = detail.get("body") or {}
    blocks = body.get("blocks") or []
    outcome = ""
    for blk in blocks:
        if blk.get("id") == "outcome" or blk.get("label") == "outcome":
            outcome = re.sub(r"\s+", " ", str(blk.get("markdown") or "")).strip()
            break
    related_raw = body.get("related") or []
    related_ids: list[str] = []
    for r in related_raw:
        if isinstance(r, (str, int)):
            related_ids.append(str(r))
        elif isinstance(r, dict) and r.get("id") is not None:
            related_ids.append(str(r["id"]))
    full_md = "\n".join(
        str(b.get("markdown") or "")
        for b in blocks[:6]
        if b.get("id") != "outcome" and b.get("label") != "outcome"
    )
    taxa = []
    seen = set()
    for m in _ITALIC_TAXON.findall(full_md):
        if m.lower() in _NON_TAXON_ITALICS:
            continue
        if m not in seen:
            seen.add(m)
            taxa.append(m)
        if len(taxa) >= 6:
            break
    return {
        "outcome": outcome,
        "related_ids": sorted(set(related_ids)),
        "taxa": taxa,
        "files": detail.get("files") or [],
    }


def conjecture_to_audit_input(
    record: ConjectureRecord,
    detail: dict[str, Any] | None = None,
) -> AuditInput:
    detail_text = extract_plain_text(detail) if detail else ""
    meta = extract_detail_metadata(detail)
    claim = record.summary or record.title
    combined = f"{record.title}\n{record.summary}\n{detail_text}"
    accessions = extract_accessions(combined)
    # A catalog mention is a data-discovery lead, not an observed homolog.
    bioprojects = sorted({a for a in accessions if a.startswith("PRJ")})
    biosamples = sorted({a for a in accessions if a.startswith("SAM")})
    # Also grab italic taxa from card summary (works even without detail download)
    card_taxa = _ITALIC_TAXON.findall(record.summary or "")
    taxa = list(dict.fromkeys([*card_taxa, *meta["taxa"]]))
    # Prioritize specific scientific taxa before generic broad topics for cleaner Gate-1 queries
    keywords: list[str] = []
    for t in taxa[:3]:
        keywords.append(t)
    for t in record.topics:
        if 3 <= len(t) <= 40 and t not in keywords:
            keywords.append(t)
        if len(keywords) >= 8:
            break
    return AuditInput(
        target_id=f"conj_{record.id}",
        title=record.title,
        claim=claim,
        section=record.section,
        keywords=keywords,
        accessions=accessions[:50],
        candidate_bioprojects=bioprojects,
        candidate_biosamples=biosamples,
        outcome_note=meta["outcome"],
        related_ids=meta["related_ids"],
        source_url=record.url,
    )
