"""Bayesian log-odds evidence updating and Expected Information Gain per Dollar (bits/$) planner."""

from __future__ import annotations

import math
from typing import Any, Literal

from ..models import AuditInput, BayesianSummary, FalsificationStep, GateResult, GateStatus


def _clamp_p(p: float) -> float:
    return max(1e-4, min(1.0 - 1e-4, p))


def binary_entropy(p: float) -> float:
    p = _clamp_p(p)
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def bayes_update(prior: float, lr: float) -> float:
    p = _clamp_p(prior)
    odds = p / (1.0 - p)
    post_odds = odds * max(1e-3, min(1e3, lr))
    return _clamp_p(post_odds / (1.0 + post_odds))


def sagan_prior(inp: AuditInput) -> tuple[float, str]:
    """Calibrated prior probability following 'extraordinary claims require extraordinary evidence'."""
    text = f"{inp.section} {inp.title} {inp.claim}".lower()
    if any(k in text for k in ("23rd amino acid", "8-letter", "eight-letter", "16-letter", "five-letter", "new nucleotide")):
        return 0.08, "改写中心法则/标准遗传密码属于极非凡主张，设定保守先验 8%。"
    if inp.section in ("genetic-codes", "central-dogma"):
        return 0.14, f"分区 `{inp.section}` 涉及核心分子法则扩展，设定先验 14%。"
    if inp.section in ("gene-editors", "splicing", "genome-rearrangement"):
        return 0.24, f"分区 `{inp.section}` 为高价值非常规分子机制，设定先验 24%。"
    if inp.section in ("animals-and-humans", "cellular-complexity"):
        return 0.28, f"分区 `{inp.section}` 多为转录组/演化新家族候选，设定先验 28%。"
    if inp.section == "mobile-dna":
        return 0.34, "移动 DNA 元件多样性极高，新机制基线先验 34%。"
    return 0.22, "通用新生物学猜想默认先验 22%。"


def _gate_likelihood_ratio(g: GateResult) -> tuple[float, str]:
    """Map gate outcome to an interpretable, conservative likelihood ratio P(E|H) / P(E|not H)."""
    if g.status in (GateStatus.SKIP, GateStatus.PENDING_CLOUD):
        return 1.0, "未执行或待云端完成（LR=1.0）"

    if g.gate == 1:  # Literature novelty (mostly eliminates duplicates rather than proving truth)
        if g.status == GateStatus.PASS:
            return 1.35, "严格检索 0 命中，轻微提升新颖性权重"
        if g.status == GateStatus.WARN:
            return 0.90, "存在少量相近文献，略微下调"
        return 0.55, "大量文献命中（可能已被报道或检索词偏宽）"

    if g.gate == 2:  # Contamination / artifact screening
        if g.status == GateStatus.PASS:
            return 1.50, "无明显接头/高N/严重嵌合，排除一类常见伪影"
        if g.status == GateStatus.WARN:
            return 0.65, "存在中度组成异常（HGT 或嵌合待区分）"
        return 0.18, "检出高危载体/污染/极端 GC 偏移，大幅压低后验"

    if g.gate == 3:  # Independent project replication & dN/dS
        if g.metrics.get("evidence_scope") == "catalog_metadata_only":
            return 1.0, "Catalog accessions are discovery metadata, not homolog replication."
        n_proj = int(g.metrics.get("independent_project_count") or 0)
        dnds = (g.metrics.get("dnds") or {}).get("dN_dS")
        lr = 1.0
        parts: list[str] = []
        if n_proj >= 5:
            lr *= 3.2
            parts.append(f"{n_proj} 个独立项目复现")
        elif n_proj >= 2:
            lr *= 1.8
            parts.append(f"{n_proj} 个独立项目复现")
        elif n_proj == 1:
            lr *= 0.30
            parts.append("仅 1 个项目（单样本污染风险）")
        if dnds is not None:
            r = float(dnds)
            if r <= 0.4:
                lr *= 3.0
                parts.append(f"强纯化选择 dN/dS={r}")
            elif r <= 0.85:
                lr *= 1.4
                parts.append(f"中度纯化选择 dN/dS={r}")
            else:
                lr *= 0.35
                parts.append(f"无纯化选择 dN/dS={r}")
        return lr, "，".join(parts) or "演化保守性更新"

    if g.gate == 4:  # Multi-model structure cross-check
        if g.status == GateStatus.PASS:
            return 3.0, "独立结构模型高置信度一致（ipTM/pLDDT 达标）"
        if g.status == GateStatus.WARN:
            return 1.1, "结构指标部分达标"
        return 0.35, "独立结构模型不支持稳定折叠/结合界面"

    if g.gate == 5:  # Remote structural homology (VIA-align + optional reverse-backbone decoy) & RNA
        rd = g.metrics.get("reverse_decoy") or {}
        rd_verdict = rd.get("overall_verdict")
        if rd_verdict == "LIKELY_ARTIFACT":
            return 0.30, "VIA-align 反向骨架红队拦截：倒序骨架打出接近 Z-score（疑似螺旋/重复假阳性）"
        if rd_verdict == "GENUINE_FOLD_PREFERENCE":
            return 3.40, "VIA-align 强结构同源且显著击败反向/镜像骨架替身"
        if g.status == GateStatus.PASS:
            return 2.6, "VIA-align 强结构同源或稳定 RNA 折叠信号"
        if g.status == GateStatus.WARN:
            return 1.15, "中等结构/RNA 线索"
        return 0.60, "未见显著结构支持"

    if g.gate == 6:  # Stability & alanine-scan negative control
        if g.status == GateStatus.PASS:
            return 4.2, "关键位点突变对照显著削弱结合（强因果机制信号）"
        if g.status == GateStatus.WARN:
            return 1.2, "突变影响温和"
        return 0.22, "突变未削弱结合，高度疑似非特异性对接假阳性"

    return 1.0, "中性"


# Library of next-step diagnostic assays: (id, name, stage, cost_usd, time_hours, tpr, fpr, gate_req, rationale)
_ASSAY_CATALOG: list[tuple[str, str, Literal["dry_lab", "cloud_gpu", "wet_lab"], float, float, float, float, int | None, str]] = [
    (
        "sra_raw_reads",
        "原始 SRA reads 回帖 + contig 污染/深度核验",
        "dry_lab",
        0.0,
        1.5,
        0.88,
        0.22,
        2,
        "零经费就能抓出组装嵌合体、接头残留与低覆盖度测序错配。",
    ),
    (
        "mgdb_multi_project",
        "跨 BioProject 同源检索 + 框内 dN/dS 纯化选择",
        "dry_lab",
        0.0,
        2.0,
        0.85,
        0.18,
        3,
        "在 3+ 个独立实验室样本中复现且 dN/dS < 0.5 是最强的纯计算防伪证据。",
    ),
    (
        "via_align_reverse_decoy",
        "VIA-align 远程同源 + 反转骨架阴性对照",
        "dry_lab",
        0.0,
        1.0,
        0.78,
        0.25,
        5,
        "排除纯螺旋束/重复卷曲螺旋的偶然高 Z-score（反转骨架盲测）。",
    ),
    (
        "boltz2_tri_model",
        "云端 Boltz-2 / Protenix / Chai-1 三模型复合物交叉",
        "cloud_gpu",
        3.0,
        1.0,
        0.82,
        0.15,
        4,
        "仅约 3 美元云卡费即可排除单一折叠模型幻觉并拿到定量亲和力。",
    ),
    (
        "boltz2_ala_scan",
        "催化位点丙氨酸突变对照 + OpenMM 短时 MD (50 ns)",
        "cloud_gpu",
        12.0,
        6.0,
        0.80,
        0.12,
        6,
        "若关键活性残基突变后界面/结合能不崩塌，直接省下后续所有湿实验费。",
    ),
    (
        "cell_free_pure",
        "基因合成 + 无细胞 PURE 表达单管功能测定（含突变阴性对照）",
        "wet_lab",
        450.0,
        168.0,
        0.92,
        0.04,
        None,
        "湿实验性价比之王：1 周内直接给出因果级阳性/阴性裁决。",
    ),
    (
        "lc_ms_proteomics",
        "定向质谱 LC-MS/MS / 代谢产物化学鉴定",
        "wet_lab",
        900.0,
        336.0,
        0.95,
        0.02,
        None,
        "针对新氨基酸、新修饰或未知代谢酶的分子质量铁证。",
    ),
    (
        "in_vivo_validation",
        "异源宿主/体内敲除与表型回补验证",
        "wet_lab",
        6500.0,
        1440.0,
        0.97,
        0.01,
        None,
        "终极生理功能证实，适合已拿到 Grant 且前置干/无细胞实验全过关的候选。",
    ),
]


def _expected_info_gain(p: float, tpr: float, fpr: float) -> tuple[float, float, float]:
    p = _clamp_p(p)
    p_pos = _clamp_p(p * tpr + (1.0 - p) * fpr)
    p_neg = _clamp_p(1.0 - p_pos)
    post_pos = _clamp_p((p * tpr) / p_pos)
    post_neg = _clamp_p((p * (1.0 - tpr)) / p_neg)
    h_before = binary_entropy(p)
    h_after = p_pos * binary_entropy(post_pos) + p_neg * binary_entropy(post_neg)
    eig = max(0.0, h_before - h_after)
    return eig, post_pos, post_neg


def compute_bayesian_audit(
    inp: AuditInput,
    gates: list[GateResult],
    redteam: dict[str, Any] | None = None,
) -> BayesianSummary:
    prior, reason = sagan_prior(inp)
    cur = prior
    waterfall: list[dict[str, Any]] = [
        {"step": "Prior", "label": "Sagan 先验", "lr": 1.0, "log10_bf": 0.0, "prob": round(prior, 4), "note": reason}
    ]
    total_log10 = 0.0
    done_gates: set[int] = set()

    for g in gates:
        lr, note = _gate_likelihood_ratio(g)
        nxt = bayes_update(cur, lr)
        l10 = math.log10(max(1e-3, lr))
        total_log10 += l10
        if g.status not in (GateStatus.SKIP, GateStatus.PENDING_CLOUD):
            done_gates.add(g.gate)
        waterfall.append(
            {
                "step": f"G{g.gate}",
                "label": g.name,
                "status": g.status.value,
                "lr": round(lr, 3),
                "log10_bf": round(l10, 3),
                "prob": round(nxt, 4),
                "note": note,
            }
        )
        cur = nxt

    if redteam and "passed" in redteam and not redteam.get("error"):
        if redteam["passed"]:
            lr_rt, note_rt = 2.4, f"通过红队反事实盲测 (z={redteam.get('z_margin')}, p≈{redteam.get('empirical_p')})"
        else:
            lr_rt, note_rt = 0.35, f"未击败红队伪影替身 (z={redteam.get('z_margin')}, p≈{redteam.get('empirical_p')})"
        nxt = bayes_update(cur, lr_rt)
        l10 = math.log10(lr_rt)
        total_log10 += l10
        waterfall.append(
            {
                "step": "RT",
                "label": "红队反事实盲测",
                "status": "PASS" if redteam["passed"] else "FAIL",
                "lr": lr_rt,
                "log10_bf": round(l10, 3),
                "prob": round(nxt, 4),
                "note": note_rt,
            }
        )
        cur = nxt

    # Build minimal-cost falsification plan for remaining assays
    plan: list[FalsificationStep] = []
    for aid, name, stage, cost, hours, tpr, fpr, gate_req, rationale in _ASSAY_CATALOG:
        if gate_req is not None and gate_req in done_gates:
            continue
        eig, p_pos, p_neg = _expected_info_gain(cur, tpr, fpr)
        eff = eig / max(cost, 1.0)
        plan.append(
            FalsificationStep(
                action_id=aid,
                name=name,
                stage=stage,
                cost_usd=cost,
                time_hours=hours,
                eig_bits=round(eig, 4),
                bits_per_dollar=round(eff, 5),
                lr_positive=round(tpr / fpr, 2),
                lr_negative=round((1.0 - tpr) / (1.0 - fpr), 3),
                posterior_if_pos=round(p_pos, 4),
                posterior_if_neg=round(p_neg, 4),
                rationale=rationale,
            )
        )
    plan.sort(key=lambda s: (-s.bits_per_dollar, -s.eig_bits, s.cost_usd))

    return BayesianSummary(
        prior=round(prior, 4),
        posterior=round(cur, 4),
        prior_reason=reason,
        total_log10_bf=round(total_log10, 3),
        entropy_bits=round(binary_entropy(cur), 4),
        waterfall=waterfall,
        falsification_plan=plan,
    )
