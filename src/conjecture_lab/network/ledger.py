"""Deterministic attribution ledger, CONTRIBUTORS.md, and CITATION.cff generator.

Scoring rules (matching CHARTER.md):
- Initial valid submission:         1.0x base points
- First independent replication:    0.8x base points (promotes task -> VERIFIED)
- Additional consistent duplicates: 0.1x base points (recorded, prevents point farming)
- Conflicting submission:           0.2x pending arbitration (marks task -> DISPUTED)
- Accepted falsification/dispute:   2.0x base points (recorded by stewards in accepted_disputes.json)

4-tier Authorship Ladder:
- Tier 4 · Steward:     listed in network/stewards.json
- Tier 3 · Track Lead:  listed in network/track_leads.json
- Tier 2 · Co-Author:   >= 50 pts OR completed all 6 task types for >= 1 conjecture OR >= 1 accepted dispute
- Tier 1 · Contributor: >= 1 merged receipt
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .. import __version__
from ..models import utc_now
from .registry import load_registry, save_registry
from .schema import TASK_SPECS, Receipt
from .verify import compare_receipts, is_empty_skip_receipt, is_reference_receipt, load_all_receipts

COAUTHOR_MIN_POINTS = 50.0


def _load_json_list(path: Path) -> list[str]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(x).strip().lstrip("@") for x in data if str(x).strip()]
    except Exception:
        pass
    return []


def _load_accepted_disputes(path: Path) -> set[tuple[str, str]]:
    """Return set of (task_id, contributor_lower) approved by stewards."""
    if not path.exists():
        return set()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        out: set[tuple[str, str]] = set()
        for item in data or []:
            if isinstance(item, dict) and item.get("task_id") and item.get("contributor"):
                out.add((str(item["task_id"]), str(item["contributor"]).strip().lstrip("@").lower()))
        return out
    except Exception:
        return set()


def _load_bonus_awards(path: Path) -> list[dict[str, Any]]:
    """Optional steward-approved code/review bonus awards: [{contributor, points, role, reason}]."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def rebuild_ledger(
    network_dir: Path,
    root_dir: Path,
    write_files: bool = True,
    repo_slug: str = "LBD-Literature-Based-Discovery/conjecture-lab",
    consortium_name: str = "The LBD Conjecture-Lab Consortium",
) -> dict[str, Any]:
    reg_path = network_dir / "registry.jsonl"
    tasks = load_registry(reg_path)
    task_map = {t.task_id: t for t in tasks}

    stewards = {s.lower() for s in _load_json_list(network_dir / "stewards.json")}
    track_leads = {s.lower() for s in _load_json_list(network_dir / "track_leads.json")}
    accepted_disputes = _load_accepted_disputes(network_dir / "accepted_disputes.json")
    bonuses = _load_bonus_awards(network_dir / "bonus_awards.json")

    all_pairs = load_all_receipts(network_dir / "receipts")
    by_task: dict[str, list[Receipt]] = defaultdict(list)
    for _, rec in all_pairs:
        if rec.task_id in task_map:
            by_task[rec.task_id].append(rec)

    contrib: dict[str, dict[str, Any]] = {}
    recent_events: list[dict[str, Any]] = []
    open_disputes: list[dict[str, Any]] = []

    def _slot(handle: str, rec: Receipt | None = None) -> dict[str, Any]:
        key = handle.lower()
        if key not in contrib:
            contrib[key] = {
                "handle": handle,
                "display_name": handle,
                "orcid": "",
                "affiliation": "",
                "points": 0.0,
                "tasks_total": 0,
                "initial_count": 0,
                "replication_count": 0,
                "dispute_won_count": 0,
                "credit_roles": set(),
                "sections": set(),
                "conjectures": set(),
                "conjecture_task_types": defaultdict(set),
            }
        slot = contrib[key]
        if rec:
            if rec.display_name:
                slot["display_name"] = rec.display_name
            if rec.orcid:
                slot["orcid"] = rec.orcid
            if rec.affiliation:
                slot["affiliation"] = rec.affiliation
        return slot

    for t in tasks:
        recs = sorted(by_task.get(t.task_id, []), key=lambda r: (r.created_at, r.contributor.lower()))
        t.receipt_count = len(recs)
        t.verified_by = [r.contributor for r in recs]
        if not recs:
            t.status = "OPEN"
            continue

        base_pts = float(TASK_SPECS[t.task_type]["points"])
        non_dispute = [r for r in recs if is_reference_receipt(r)]
        ref: Receipt | None = non_dispute[0] if non_dispute else None
        consistent_reps = 0
        has_conflict = False
        has_open_dispute = False

        for r in recs:
            slot = _slot(r.contributor, r)
            roles = r.credit_roles or TASK_SPECS[t.task_type]["default_credit"]
            slot["credit_roles"].update(roles)
            slot["sections"].add(t.section)
            slot["conjectures"].add(t.conjecture_id)
            slot["tasks_total"] += 1

            award_kind = "initial"
            mult = 0.0
            if r.kind == "dispute":
                if (t.task_id, r.contributor.lower()) in accepted_disputes:
                    award_kind = "dispute_won"
                    mult = 2.0
                    slot["dispute_won_count"] += 1
                else:
                    award_kind = "dispute_pending"
                    mult = 0.0
                    has_open_dispute = True
                    open_disputes.append(
                        {"task_id": t.task_id, "contributor": r.contributor, "notes": r.notes[:180], "created_at": r.created_at}
                    )
            elif is_empty_skip_receipt(r):
                award_kind = "skipped_unscored"
                mult = 0.0
            elif ref is not None and r.contributor.lower() == ref.contributor.lower():
                award_kind = "initial"
                mult = 1.0
                slot["initial_count"] += 1
            elif ref is not None:
                ok, diffs = compare_receipts(ref, r)
                if ok:
                    consistent_reps += 1
                    award_kind = "replication"
                    mult = 0.8 if consistent_reps == 1 else 0.1
                    slot["replication_count"] += 1
                else:
                    has_conflict = True
                    award_kind = "conflict"
                    mult = 0.2
                    open_disputes.append(
                        {
                            "task_id": t.task_id,
                            "contributor": r.contributor,
                            "notes": "; ".join(diffs),
                            "created_at": r.created_at,
                        }
                    )
            else:
                mult = 1.0

            # A zero-signal receipt or unresolved/conflicting dispute is not a completed task.
            if award_kind in {"initial", "replication", "dispute_won"}:
                slot["conjecture_task_types"][t.conjecture_id].add(t.task_type)
            earned = round(base_pts * mult, 2)
            slot["points"] = round(slot["points"] + earned, 2)
            recent_events.append(
                {
                    "created_at": r.created_at,
                    "task_id": t.task_id,
                    "contributor": r.contributor,
                    "award_kind": award_kind,
                    "verdict": r.verdict,
                    "points": earned,
                }
            )

        if has_open_dispute or has_conflict:
            t.status = "DISPUTED"
        elif consistent_reps >= 1:
            t.status = "VERIFIED"
        else:
            t.status = "SUBMITTED"

    # Ensure stewards appear even before the first receipt
    for sw in _load_json_list(network_dir / "stewards.json"):
        slot = _slot(sw)
        slot["credit_roles"].update({"Conceptualization", "Software", "Project administration"})

    # Apply steward-approved code/review bonuses
    for b in bonuses:
        h = str(b.get("contributor") or "").strip().lstrip("@")
        pts = float(b.get("points") or 0.0)
        if not h or pts == 0:
            continue
        slot = _slot(h)
        slot["points"] = round(slot["points"] + pts, 2)
        if b.get("role"):
            slot["credit_roles"].add(str(b["role"]))
        if b.get("display_name"):
            slot["display_name"] = str(b["display_name"]).strip()
        if b.get("orcid"):
            slot["orcid"] = str(b["orcid"]).strip()
        if b.get("affiliation"):
            slot["affiliation"] = str(b["affiliation"]).strip()

    # Finalize tiers & serialize leaderboard
    leaderboard: list[dict[str, Any]] = []
    for key, slot in contrib.items():
        full_conj = sum(1 for s in slot["conjecture_task_types"].values() if len(s) >= len(TASK_SPECS))
        if key in stewards:
            tier, tier_rank = "Tier 4 · Steward", 4
        elif key in track_leads:
            tier, tier_rank = "Tier 3 · Track Lead", 3
        elif (
            slot["points"] >= COAUTHOR_MIN_POINTS
            or full_conj >= 1
            or slot["dispute_won_count"] >= 1
        ):
            tier, tier_rank = "Tier 2 · Co-Author", 2
        else:
            tier, tier_rank = "Tier 1 · Contributor", 1
        leaderboard.append(
            {
                "handle": slot["handle"],
                "display_name": slot["display_name"],
                "orcid": slot["orcid"],
                "affiliation": slot["affiliation"],
                "points": slot["points"],
                "tier": tier,
                "tier_rank": tier_rank,
                "tasks_total": slot["tasks_total"],
                "initial_count": slot["initial_count"],
                "replication_count": slot["replication_count"],
                "dispute_won_count": slot["dispute_won_count"],
                "full_conjectures_completed": full_conj,
                "credit_roles": sorted(slot["credit_roles"]),
                "sections": sorted(slot["sections"]),
                "conjecture_count": len(slot["conjectures"]),
            }
        )
    leaderboard.sort(key=lambda c: (-c["tier_rank"], -c["points"], c["handle"].lower()))
    recent_events.sort(key=lambda e: e["created_at"], reverse=True)

    status_counts = Counter(t.status for t in tasks)
    by_type = {
        tt: {
            "total": sum(1 for t in tasks if t.task_type == tt),
            "verified": sum(1 for t in tasks if t.task_type == tt and t.status == "VERIFIED"),
            "submitted": sum(1 for t in tasks if t.task_type == tt and t.status == "SUBMITTED"),
            "disputed": sum(1 for t in tasks if t.task_type == tt and t.status == "DISPUTED"),
        }
        for tt in TASK_SPECS
    }

    by_track: dict[str, dict[str, Any]] = {}
    tracks = sorted({t.meta_cluster for t in tasks if t.meta_cluster})
    for tr in tracks:
        sub = [t for t in tasks if t.meta_cluster == tr]
        ver = sum(1 for t in sub if t.status == "VERIFIED")
        by_track[tr] = {
            "total": len(sub),
            "verified": ver,
            "submitted": sum(1 for t in sub if t.status == "SUBMITTED"),
            "disputed": sum(1 for t in sub if t.status == "DISPUTED"),
            "completion_pct": round(100.0 * ver / max(1, len(sub)), 1),
        }

    ledger = {
        "schema_version": 1,
        "updated_at": utc_now(),
        "repo": repo_slug,
        "consortium": consortium_name,
        "stats": {
            "total_tasks": len(tasks),
            "open": status_counts["OPEN"],
            "submitted": status_counts["SUBMITTED"],
            "verified": status_counts["VERIFIED"],
            "disputed": status_counts["DISPUTED"],
            "total_receipts": len(all_pairs),
            "total_contributors": len(leaderboard),
            "coauthors_count": sum(1 for c in leaderboard if c["tier_rank"] >= 2),
            "completion_pct": round(100.0 * status_counts["VERIFIED"] / max(1, len(tasks)), 2),
            "by_type": by_type,
            "by_track": by_track,
        },
        "leaderboard": leaderboard,
        "open_disputes": open_disputes[:100],
        "recent_events": recent_events[:50],
    }

    if write_files:
        network_dir.mkdir(parents=True, exist_ok=True)
        save_registry(tasks, reg_path)
        (network_dir / "ledger.json").write_text(
            json.dumps(ledger, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (root_dir / "CONTRIBUTORS.md").write_text(
            render_contributors_md(ledger), encoding="utf-8"
        )
        (root_dir / "CITATION.cff").write_text(
            render_citation_cff(ledger, repo_slug=repo_slug, consortium_name=consortium_name),
            encoding="utf-8",
        )
    return ledger


def render_contributors_md(ledger: dict[str, Any]) -> str:
    st = ledger["stats"]
    lines = [
        "# Contributors & Attribution Ledger",
        "",
        "> Auto-generated by `conjecture-lab net ledger` from verified receipts in `network/receipts/`. "
        "See [CHARTER.md](CHARTER.md) for CRediT roles, scoring multipliers, and the 4-tier authorship ladder.",
        "",
        f"- **Updated (UTC)**: `{ledger['updated_at']}`",
        f"- **Network Progress**: `{st['verified']}` VERIFIED / `{st['submitted']}` SUBMITTED / "
        f"`{st['disputed']}` DISPUTED / `{st['open']}` OPEN (total **{st['total_tasks']}** micro-tasks, "
        f"**{st['completion_pct']}%** independently verified)",
        f"- **Contributors**: **{st['total_contributors']}** total (**{st['coauthors_count']}** eligible for Tier 2+ paper co-authorship)",
        "",
        "## Leaderboard",
        "",
        "| Rank | Contributor | Tier | Points | Initial / Rep / Disputes | ORCID | CRediT Roles |",
        "| :---: | :--- | :--- | :---: | :---: | :--- | :--- |",
    ]
    for i, c in enumerate(ledger["leaderboard"], 1):
        orcid = f"[{c['orcid']}](https://orcid.org/{c['orcid']})" if c["orcid"] else "-"
        roles = ", ".join(c["credit_roles"][:5]) or "-"
        label = f"@{c['handle']}" + (f" ({c['display_name']})" if c["display_name"] and c["display_name"] != c["handle"] else "")
        lines.append(
            f"| {i} | {label} | {c['tier']} | **{c['points']:g}** | "
            f"{c['initial_count']} / {c['replication_count']} / {c['dispute_won_count']} | {orcid} | {roles} |"
        )
    lines.extend(
        [
            "",
            "## Progress by Micro-Task Type",
            "",
            "| Type | Description | Hardware | Points | Verified / Submitted / Total |",
            "| :--- | :--- | :---: | :---: | :---: |",
        ]
    )
    for tt, spec in TASK_SPECS.items():
        bt = st["by_type"].get(tt) or {}
        lines.append(
            f"| `{tt}` | {spec['label']} | `{spec['hardware']}` | {spec['points']} | "
            f"{bt.get('verified',0)} / {bt.get('submitted',0)} / {bt.get('total',0)} |"
        )
    lines.append("")
    if ledger.get("open_disputes"):
        lines.extend(["## Open Disputes / Arbitration Queue", ""])
        for d in ledger["open_disputes"][:20]:
            lines.append(f"- `{d['task_id']}` by `@{d['contributor']}`: {d['notes']}")
        lines.append("")
    return "\n".join(lines)


def render_citation_cff(
    ledger: dict[str, Any],
    repo_slug: str = "LBD-Literature-Based-Discovery/conjecture-lab",
    consortium_name: str = "The LBD Conjecture-Lab Consortium",
) -> str:
    lines = [
        'cff-version: 1.2.0',
        'message: "If you use this software or the community-audited conjecture benchmark, please cite it as below."',
        'type: software',
        'title: "Conjecture Lab: A Decentralized Dry-Lab Auditing and Discovery Workbench for AI-Generated Biological Conjectures"',
        f'version: "{__version__}"',
        'license: Apache-2.0',
        f'repository-code: "https://github.com/{repo_slug}"',
        'authors:',
    ]
    # Include all Tier 2+ (Co-Author, Track Lead, Steward) as named authors, plus the Consortium
    named = [c for c in ledger["leaderboard"] if c["tier_rank"] >= 2]
    for c in named:
        name = c["display_name"] or c["handle"]
        parts = name.strip().split()
        if len(parts) >= 2:
            lines.append(f'  - family-names: "{parts[-1]}"')
            lines.append(f'    given-names: "{" ".join(parts[:-1])}"')
        else:
            lines.append(f'  - alias: "{c["handle"]}"')
        if c["orcid"]:
            lines.append(f'    orcid: "https://orcid.org/{c["orcid"]}"')
        if c["affiliation"]:
            lines.append(f'    affiliation: "{c["affiliation"]}"')
    lines.append(f'  - name: "{consortium_name}"')
    lines.extend(
        [
            'keywords:',
            '  - ai4science',
            '  - bioinformatics',
            '  - claude-conjectures',
            '  - via-align',
            '  - bayesian-inference',
            '  - structural-biology',
        ]
    )
    return "\n".join(lines) + "\n"
