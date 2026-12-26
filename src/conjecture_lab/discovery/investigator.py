"""Layer 2: Investigator Agent — reuses Direction 2's tools to enrich RAW leads into Evidence Cards."""

from __future__ import annotations

import json
from typing import Any

from ..config import AppConfig
from ..llm import LLMRouter
from ..models import AnomalyCandidate, LeadRecord, LeadStatus
from ..tools.contamination import inspect_dna_contamination
from ..tools.info_theory import analyze_dna_signal
from ..tools.literature import check_literature_novelty
from ..tools.redteam import redteam_dna_sequence


def investigate_lead(
    lead: LeadRecord,
    candidate: AnomalyCandidate | None,
    cfg: AppConfig,
    router: LLMRouter,
    offline: bool = False,
) -> LeadRecord:
    card: dict[str, Any] = dict(lead.evidence_card or {})

    # Tool 1: Literature check
    lit = check_literature_novelty(
        title=f"{lead.anomaly_type.replace('_', ' ')} {lead.title}",
        keywords=[lead.anomaly_type.replace("_", " "), lead.profile],
        max_hits=6,
        offline=offline,
    )
    card["literature"] = {
        "strict_query": lit.get("strict_query"),
        "strict_hits": lit.get("strict_hits"),
        "broad_hits": lit.get("broad_hits"),
        "offline": lit.get("offline", False),
        "top_titles": [p.get("title") for p in (lit.get("papers") or [])[:3]],
    }

    # Tool 2: Local DNA contamination check if window preview exists
    dna_preview = (candidate.payload.get("dna_preview") if candidate else "") or ""
    if dna_preview and len(dna_preview) >= 200:
        contam = inspect_dna_contamination(
            dna_preview,
            window_bp=min(cfg.audit.gc_window_bp, 300),
            step_bp=150,
            gc_z_warn=cfg.audit.gc_zscore_warn,
            gc_z_fail=cfg.audit.gc_zscore_fail,
        )
        card["contamination"] = contam
        card["signal"] = analyze_dna_signal(dna_preview, window=min(500, max(120, len(dna_preview) // 4)), step=250)
        card["redteam"] = redteam_dna_sequence(dna_preview, n_markov=8)

    # Optional LLM synthesis to sharpen hypothesis & identify evidence gaps
    sys_prompt = (
        "你是科学发现流水线的 Layer-2 Investigator Agent。结合已有工具取证结果，输出严格 JSON：\n"
        '{"refined_hypothesis": "更精确的可证伪表述", "supporting_points": ["..."], "missing_evidence": ["..."]}'
    )
    try:
        llm_res = router.complete_json(
            "investigator",
            sys_prompt,
            json.dumps(
                {"title": lead.title, "hypothesis": lead.hypothesis, "evidence_card": card},
                ensure_ascii=False,
            ),
        )
    except Exception:
        llm_res = None

    if isinstance(llm_res, dict) and llm_res.get("refined_hypothesis"):
        lead.hypothesis = str(llm_res["refined_hypothesis"])
        card["supporting_points"] = llm_res.get("supporting_points") or []
        card["missing_evidence"] = llm_res.get("missing_evidence") or []
    else:
        card["supporting_points"] = [f"Layer-0 异常分={lead.initial_score}"]
        if candidate and candidate.mode == "lightcurve_jsonl":
            card["missing_evidence"] = ["Known-object catalog comparison", "Independent sector/observation",
                                        "Instrumental and stellar variability checks", "Period-alias checks"]
        else:
            card["missing_evidence"] = ["跨独立 BioProject 同源复现", "Boltz-2 / VIA-align 独立结构验证"]

    lead.evidence_card = card
    lead.status = LeadStatus.ENRICHED
    return lead
