"""Layer 1: Explorer Agent — turns prescreened anomaly candidates into structured RAW leads."""

from __future__ import annotations

import json
import uuid
from typing import Any

from ..llm import LLMRouter, batch_run
from ..models import AnomalyCandidate, LeadRecord, LeadStatus


def _heuristic_lead(cand: AnomalyCandidate, run_id: str, profile_name: str) -> LeadRecord:
    f = cand.features
    if cand.mode == "fasta_window":
        dr = float(f.get("direct_repeat_density", 0))
        gc_diff = float(f.get("gc_diff", 0))
        ir = int(f.get("inverted_repeat_count", 0))
        if dr >= 0.05:
            atype = "repeat_array_candidate"
            title = f"{cand.coords} 检出高密度短重复阵列（疑似 CRISPR/FRIDGE 样位点）"
        elif gc_diff >= 0.12:
            atype = "hgt_or_defense_island"
            title = f"{cand.coords} 检出显著 GC 偏移岛（ΔGC={gc_diff:.2%}，疑似 HGT/防卫模块）"
        elif ir >= 5:
            atype = "structured_rna_or_ir"
            title = f"{cand.coords} 富含反向重复/发夹结构（{ir} 处，疑似功能 RNA）"
        else:
            atype = "coding_or_entropy_anomaly"
            title = f"{cand.coords} 存在局部组成/编码密度异常"
        hyp = (
            f"在窗口 {cand.coords} 中（异常分 {cand.score}），"
            f"GC 偏移={gc_diff:.2%}、3-mer 熵={f.get('entropy_3mer')}、短重复密度={dr:.4f}、"
            f"反向重复数={ir}、终止密码子率={f.get('stop_codon_rate')}。需排查是否为真实新功能模块或组装伪影。"
        )
    elif cand.mode == "via_align_tsv":
        atype = "remote_structural_homolog"
        title = f"远程结构同源候选：{cand.coords}"
        hyp = (
            f"序列一致性仅 {f.get('identity')}%，但 VIA-align z={f.get('z')}、score+z={f.get('score_plus_z')}、"
            f"覆盖度 {f.get('cover')}%，可能为跨界或高度分化的同源功能域。"
        )
    elif cand.mode == "lightcurve_jsonl":
        atype = "periodic_photometric_dip"
        title = f"Periodic photometric dip candidate: {cand.candidate_id}"
        hyp = (f"Candidate periodicity {f['period_days']:.5f} d, depth {f['depth_fraction']:.4g}, "
               f"observed events {f['observed_events']}. Not confirmation; check known catalog, "
               "period aliases, eclipsing binaries, independent sectors, variability and instrument artifacts.")
    else:
        atype = "multivariate_outlier"
        title = f"多维统计离群样本：{cand.candidate_id}"
        hyp = f"样本 {cand.candidate_id} 综合鲁棒 Z 范数为 {cand.score}，特征偏移：{json.dumps(f.get('abs_robust_z', {}))}。"

    return LeadRecord(
        lead_id=f"lead_{uuid.uuid4().hex[:10]}",
        run_id=run_id,
        profile=profile_name,
        candidate_id=cand.candidate_id,
        status=LeadStatus.RAW,
        title=title,
        hypothesis=hyp,
        anomaly_type=atype,
        coords=cand.coords,
        initial_score=cand.score,
        final_score=0.0,
        evidence_card={"candidate_features": f, "candidate_mode": cand.mode},
    )


async def _explore_one(
    cand: AnomalyCandidate,
    run_id: str,
    profile: dict[str, Any],
    router: LLMRouter,
) -> LeadRecord | None:
    profile_name = str(profile.get("name", "default"))
    focus = str((profile.get("explorer") or {}).get("focus_prompt") or "")
    sys_prompt = (
        "你是科学发现流水线的 Layer-1 Explorer Agent，擅长从原始异常窗口中发现被传统软件漏掉的现象。\n"
        f"{focus}\n"
        "请输出严格 JSON：\n"
        '{"keep": true/false, "title": "简洁中文标题", "anomaly_type": "英文短标签", '
        '"hypothesis": "具体、可被实验或二次计算证伪的猜想", "key_artifacts_to_rule_out": ["..."]}'
    )
    user_payload = {
        "candidate_id": cand.candidate_id,
        "mode": cand.mode,
        "score": cand.score,
        "coords": cand.coords,
        "features": cand.features,
        "payload": cand.payload,
    }
    res = await router.acomplete_json("explorer", sys_prompt, json.dumps(user_payload, ensure_ascii=False))
    if res is None:
        return _heuristic_lead(cand, run_id, profile_name)
    if not isinstance(res, dict) or not res.get("keep", True):
        return None
    return LeadRecord(
        lead_id=f"lead_{uuid.uuid4().hex[:10]}",
        run_id=run_id,
        profile=profile_name,
        candidate_id=cand.candidate_id,
        status=LeadStatus.RAW,
        title=str(res.get("title") or cand.coords),
        hypothesis=str(res.get("hypothesis") or ""),
        anomaly_type=str(res.get("anomaly_type") or "unknown"),
        coords=cand.coords,
        initial_score=cand.score,
        final_score=0.0,
        evidence_card={
            "candidate_features": cand.features,
            "candidate_mode": cand.mode,
            "key_artifacts_to_rule_out": res.get("key_artifacts_to_rule_out") or [],
        },
    )


def run_explorer(
    candidates: list[AnomalyCandidate],
    run_id: str,
    profile: dict[str, Any],
    router: LLMRouter,
    max_windows: int = 50,
    concurrency: int = 4,
) -> list[LeadRecord]:
    selected = candidates[:max_windows]
    results = batch_run(
        [_explore_one(c, run_id, profile, router) for c in selected],
        concurrency=concurrency,
    )
    return [r for r in results if r is not None]
