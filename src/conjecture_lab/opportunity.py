"""Opportunity Map builder: scans cached conjecture page.json files for claim status & unclaimed gems."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .catalog import extract_accessions, extract_detail_metadata, extract_plain_text
from .config import AppConfig
from .db import LabDB
from .models import AuditInput
from .audit.bayesian import sagan_prior

_BY_ORG_RE = re.compile(r"\bby\b\s*\*?\s*(?:the\s+)?([^.;\n]{3,80})", flags=re.IGNORECASE)
_MD_STRIP_RE = re.compile(r"[*_`]+")
_ORG_TRIM_RE = re.compile(
    r"(?:,\s*(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?|\d{4})\b|\s+Test\s+under\s+way\b|\s*!\[|[:–—]\s).*",
    flags=re.IGNORECASE,
)


def classify_outcome(outcome_md: str, is_cached: bool) -> tuple[str, str]:
    """Return (status, organization) where status in UNCLAIMED/CLAIMED/CONFIRMED/REFUTED/UNCACHED."""
    if not is_cached:
        return "UNCACHED", ""
    clean = _MD_STRIP_RE.sub("", outcome_md or "").strip()
    if not clean:
        return "UNCLAIMED", ""
    low = clean.lower()
    if any(
        k in low
        for k in (
            "experimentally supported",
            "experimentally confirmed",
            "experimentally validated",
            "confirmed",
            "validated",
            "verified",
            "replicated",
            "supported in lab",
        )
    ):
        status = "CONFIRMED"
    elif any(k in low for k in ("refuted", "falsified", "disproved", "retracted", "artifact", "negative result")):
        status = "REFUTED"
    elif any(k in low for k in ("being tested", "in progress", "under test", "testing", "claimed", "funded", "awarded")):
        status = "CLAIMED"
    else:
        status = "CLAIMED"
    m = _BY_ORG_RE.search(clean)
    org = _ORG_TRIM_RE.sub("", m.group(1)).strip().rstrip(" ,.*") if m else ""
    return status, org


def load_cached_details(catalog_dir: Path) -> dict[str, dict[str, Any]]:
    details: dict[str, dict[str, Any]] = {}
    if not catalog_dir.exists():
        return details
    for p in catalog_dir.glob("c_*_v*.json"):
        m = re.match(r"c_(\d+)_v(\d+)\.json$", p.name)
        if not m:
            continue
        cid = m.group(1)
        ver = int(m.group(2))
        prev = details.get(cid)
        if prev and int(prev.get("version") or 0) >= ver:
            continue
        try:
            details[cid] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
    return details


def build_opportunity_map(
    cfg: AppConfig,
    db: LabDB,
    meta_member_ids: set[str] | None = None,
) -> dict[str, Any]:
    records = db.query_conjectures(limit=2000)
    details = load_cached_details(cfg.paths.catalog_dir)
    meta_set = meta_member_ids or set()

    entries: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    org_counts: Counter[str] = Counter()
    org_status_counts: dict[str, Counter[str]] = {}
    section_unclaimed: Counter[str] = Counter()

    for rec in records:
        det = details.get(rec.id)
        is_cached = det is not None
        meta = extract_detail_metadata(det) if is_cached else {"outcome": "", "related_ids": [], "taxa": [], "files": []}
        status, org = classify_outcome(meta["outcome"], is_cached)
        status_counts[status] += 1
        if org:
            org_counts[org] += 1
            org_status_counts.setdefault(org, Counter())[status] += 1
        if status == "UNCLAIMED":
            section_unclaimed[rec.section] += 1

        accs = extract_accessions(extract_plain_text(det)) if is_cached else []
        bioprojects = sorted({a for a in accs if a.startswith("PRJ")})
        biosamples = sorted({a for a in accs if a.startswith("SAM")})
        srrs = sorted({a for a in accs if a.startswith(("SRR", "ERR", "DRR"))})
        assemblies = sorted({a for a in accs if a.startswith(("GCA_", "GCF_"))})
        data_files = [
            f.get("name", "")
            for f in (meta["files"] or [])
            if not str(f.get("name", "")).lower().endswith((".svg", ".png", ".jpg", ".jpeg", ".webp"))
        ]
        prior, _ = sagan_prior(
            AuditInput(target_id=f"conj_{rec.id}", title=rec.title, claim=rec.summary, section=rec.section)
        )
        in_meta = rec.id in meta_set

        # Opportunity score highlights UNCLAIMED conjectures with rich reproducible accessions & strong meta-links
        if status == "UNCLAIMED":
            opp = (
                40.0
                + min(25.0, 5.0 * len(bioprojects))
                + min(12.0, 2.0 * len(srrs) + 2.0 * len(assemblies))
                + min(10.0, 2.5 * len(data_files))
                + 15.0 * prior
                + (10.0 if in_meta else 0.0)
            )
        elif status == "UNCACHED":
            opp = 15.0 + 15.0 * prior + (5.0 if in_meta else 0.0)
        elif status == "CLAIMED":
            opp = 10.0 + min(10.0, 2.0 * len(bioprojects))
        else:
            opp = 0.0

        entries.append(
            {
                "id": rec.id,
                "title": rec.title,
                "short_title": rec.short_title or rec.title[:56],
                "section": rec.section,
                "url": rec.url,
                "cached": is_cached,
                "outcome_status": status,
                "outcome_org": org,
                "outcome_raw": meta["outcome"],
                "prior": round(prior, 3),
                "bioproject_count": len(bioprojects),
                "biosample_count": len(biosamples),
                "srr_count": len(srrs),
                "assembly_count": len(assemblies),
                "accession_count": len(accs),
                "related_count": len(meta["related_ids"]),
                "data_files": data_files[:8],
                "taxa": meta["taxa"][:5],
                "in_meta_cluster": in_meta,
                "opportunity_score": round(min(100.0, opp), 1),
            }
        )

    entries.sort(key=lambda e: (-e["opportunity_score"], -e["bioproject_count"], e["id"]))
    return {
        "stats": {
            "total": len(records),
            "cached": len(details),
            "unclaimed": status_counts["UNCLAIMED"],
            "claimed": status_counts["CLAIMED"],
            "confirmed": status_counts["CONFIRMED"],
            "refuted": status_counts["REFUTED"],
            "uncached": status_counts["UNCACHED"],
            "status_counts": dict(status_counts),
            "section_unclaimed": dict(section_unclaimed.most_common()),
            "top_orgs": [
                {
                    "org": o,
                    "count": c,
                    "confirmed": org_status_counts.get(o, Counter())["CONFIRMED"],
                    "claimed": org_status_counts.get(o, Counter())["CLAIMED"],
                    "refuted": org_status_counts.get(o, Counter())["REFUTED"],
                }
                for o, c in org_counts.most_common(25)
            ],
        },
        "entries": entries,
    }


def write_opportunity_outputs(opp: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "opportunity_map.json"
    js.write_text(json.dumps(opp, indent=2, ensure_ascii=False), encoding="utf-8")

    st = opp["stats"]
    lines = [
        "# Claude Conjectures 机会地图（已认领机构 vs 无人区黄金靶子）",
        "",
        f"- 总数：**{st['total']}** | 已缓存详情：**{st['cached']}** | "
        f"无人区（UNCLAIMED）：**{st['unclaimed']}** | 已认领（CLAIMED）：**{st['claimed']}** | "
        f"已证实：**{st['confirmed']}** | 已证伪：**{st['refuted']}** | 待缓存：**{st['uncached']}**",
        "",
    ]
    if st["uncached"] > 0:
        lines.extend([
            "> 提示：运行 `conjecture-lab catalog sync-details` 可批量缓存全量 270 条 `page.json`，将 `待缓存` 全部转为精确认领状态与独立 BioProject 计数。",
            "",
        ])
    else:
        lines.extend([
            f"> 全部 **{st['total']}/{st['total']}** 条公开猜想详情已缓存完成；下方机构统计区分「已证实（CONFIRMED）」与「验证中（CLAIMED）」。",
            "",
        ])

    if st["top_orgs"]:
        lines.extend(["## 已认领机构排行", "", "| 机构 / 实验室 | 总计 | 已证实 | 验证中 |", "| :--- | :---: | :---: | :---: |"])
        for row in st["top_orgs"][:20]:
            lines.append(
                f"| {row['org']} | {row['count']} | {row.get('confirmed', 0)} | {row.get('claimed', 0)} |"
            )
        lines.append("")

    unclaimed = [e for e in opp["entries"] if e["outcome_status"] == "UNCLAIMED"]
    lines.extend(
        [
            "## Top 30 无人区高性价比候选（Grant 联合申报优先池）",
            "",
            "| 机会分 | ID | 分区 | 独立项目 | 测序/组装 | 先验 | Meta | 标题 |",
            "| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    pool = unclaimed[:30] if unclaimed else opp["entries"][:20]
    for e in pool:
        lines.append(
            f"| **{e['opportunity_score']}** | #{e['id']} | `{e['section']}` | {e['bioproject_count']} | "
            f"{e['srr_count']}/{e['assembly_count']} | {e['prior']:.0%} | {'★' if e['in_meta_cluster'] else '-'} | "
            f"[{e['title']}]({e['url']}) |"
        )
    lines.append("")
    md = out_dir / "OPPORTUNITY_MAP.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    return md, js
