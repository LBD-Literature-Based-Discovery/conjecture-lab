"""Six-gate dry-lab audit pipeline (literature, contamination, conservation, structure, homology, stability)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..config import AppConfig
from ..llm import LLMRouter, make_run_id
from ..models import AuditInput, AuditReport, AuditVerdict, GateResult, GateStatus
from ..tools.conservation import evaluate_conservation
from ..tools.contamination import inspect_dna_contamination
from ..tools.info_theory import analyze_dna_signal
from ..tools.literature import check_literature_novelty
from ..tools.redteam import redteam_dna_sequence
from ..tools.rna import run_rnafold
from ..tools.sequence import read_fasta
from ..tools.structure import (
    export_boltz2_job,
    predict_esmfold_api,
    run_via_align,
    via_align_status,
)
from ..tools.struct_redteam import run_via_align_reverse_decoy
from .bayesian import compute_bayesian_audit


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")[:60] or "target"


def _load_dna(inp: AuditInput) -> str:
    if inp.dna_sequence:
        return inp.dna_sequence.strip()
    if inp.dna_fasta_path:
        entries = read_fasta(Path(inp.dna_fasta_path))
        if entries:
            return entries[0].sequence
    return ""


def _load_protein(inp: AuditInput) -> str:
    if inp.protein_sequence:
        return inp.protein_sequence.strip()
    if inp.protein_fasta_path:
        entries = read_fasta(Path(inp.protein_fasta_path))
        if entries:
            return entries[0].sequence
    return ""


def _gate1_literature(inp: AuditInput, cfg: AppConfig, offline: bool) -> GateResult:
    try:
        res = check_literature_novelty(
            title=inp.title,
            keywords=inp.keywords,
            max_hits=cfg.audit.literature_max_hits,
            offline=offline,
        )
    except Exception as exc:
        return GateResult(
            gate=1,
            name="文献与已知库查重",
            status=GateStatus.SKIP,
            score=50.0,
            summary=f"文献查重接口查询失败（已跳过）：{exc}",
            notes=["可检查网络后使用 --gates 1 重跑。"],
        )

    if offline:
        return GateResult(
            gate=1,
            name="文献与已知库查重",
            status=GateStatus.SKIP,
            score=50.0,
            summary=f"离线模式跳过实时检索（已生成检索式：`{res['strict_query']}`）。",
            metrics=res,
        )

    hits = int(res["strict_hits"])
    eng = res.get("engine", "literature")
    if hits == 0:
        status, score = GateStatus.PASS, 90.0
        summary = f"[{eng}] 严格检索命中 0 篇文献，新颖度信号强（宽泛命中 {res['broad_hits']} 篇）。"
    elif hits <= 3:
        status, score = GateStatus.WARN, 70.0
        summary = f"[{eng}] 严格检索命中 {hits} 篇高度相关文献，需人工核查是否已被先发报道。"
    elif hits <= 15:
        status, score = GateStatus.WARN, 50.0
        summary = f"[{eng}] 严格检索命中 {hits} 篇文献，可能存在相近机制或局部先例。"
    else:
        status, score = GateStatus.FAIL, 25.0
        summary = f"[{eng}] 严格检索命中 {hits} 篇文献，建议缩小关键术语并排除已知结论重复。"
    return GateResult(
        gate=1,
        name="文献与已知库查重",
        status=status,
        score=score,
        summary=summary,
        metrics=res,
    )


def _gate2_contamination(inp: AuditInput, cfg: AppConfig) -> GateResult:
    dna = _load_dna(inp)
    if not dna:
        return GateResult(
            gate=2,
            name="原始数据与污染排雷",
            status=GateStatus.SKIP,
            score=50.0,
            summary="未提供 DNA/contig 序列，无法执行滑窗 GC 偏移、载体与嵌合体检测。",
            notes=["建议提供 --dna-fasta 或在输入 JSON 中补充 dna_sequence。"],
        )
    res = inspect_dna_contamination(
        dna,
        window_bp=cfg.audit.gc_window_bp,
        step_bp=cfg.audit.gc_step_bp,
        gc_z_warn=cfg.audit.gc_zscore_warn,
        gc_z_fail=cfg.audit.gc_zscore_fail,
    )
    flags = res.get("flags") or []
    severe = [
        f for f in flags if f.startswith(("adapter_or_vector", "high_ambiguous", "extreme_gc_shift"))
    ]
    if severe:
        status, score = GateStatus.FAIL, 25.0
        summary = f"检出 {len(severe)} 项高危伪影/污染信号：{'; '.join(severe)}。"
    elif flags:
        status, score = GateStatus.WARN, 62.0
        summary = f"检出 {len(flags)} 项轻中度组成异常（可能为真实 HGT 或嵌合）：{'; '.join(flags)}。"
    else:
        status, score = GateStatus.PASS, 90.0
        summary = (
            f"序列长度 {res['length_bp']} bp，GC={res['global_gc']:.2%}，"
            f"最大滑窗 GC |z|={res['max_gc_zscore']}，半段四核苷酸余弦={res['half_tetranuc_cosine']}，未见明显污染。"
        )
    return GateResult(
        gate=2,
        name="原始数据与污染排雷",
        status=status,
        score=score,
        summary=summary,
        metrics=res,
        notes=flags,
    )


def _gate3_conservation(inp: AuditInput, cfg: AppConfig) -> GateResult:
    res = evaluate_conservation(
        homolog_projects=inp.homolog_projects,
        codon_pair=inp.codon_pair,
        min_projects=cfg.audit.min_independent_projects,
    )
    n_proj = res["independent_project_count"]
    dnds_info = res["dnds"]
    candidates = sorted(set(inp.candidate_bioprojects))
    samples = sorted(set(inp.candidate_biosamples))
    res.update(
        candidate_bioproject_count=len(candidates),
        candidate_biosample_count=len(samples),
        candidate_bioprojects=candidates,
        candidate_biosamples=samples,
        evidence_scope="supplied_homolog_or_cds" if n_proj or dnds_info else "no_sequence_evidence",
    )
    if n_proj == 0 and not dnds_info and (candidates or samples):
        res["evidence_scope"] = "catalog_metadata_only"
        return GateResult(
            gate=3,
            name="演化保守性与选择压",
            status=GateStatus.SKIP,
            score=50.0,
            summary=(
                f"仅目录元数据：{len(candidates)} 个候选 BioProject，{len(samples)} 个 BioSample；"
                "尚无跨项目同源序列复现或 dN/dS 证据。"
            ),
            metrics=res,
            notes=[
                "Catalog accession mentions are discovery leads, not independent "
                "replications. Supply actual homolog evidence or aligned CDS."
            ],
        )
    if n_proj == 0 and not dnds_info:
        return GateResult(
            gate=3,
            name="演化保守性与选择压",
            status=GateStatus.SKIP,
            score=50.0,
            summary="未提供独立 BioProject 列表或同源编码序列对（dN/dS）。",
            metrics=res,
            notes=["可从猜想页或 mgdb/NCBI 提取独立 PRJNA/PRJEB 编号与一对框内对齐 CDS 补跑。"],
        )

    score = 55.0
    notes: list[str] = []
    if n_proj >= 3:
        score += 25.0
    elif n_proj >= cfg.audit.min_independent_projects:
        score += 15.0
    elif n_proj == 1:
        score -= 20.0
        notes.append("目前仅见于 1 个独立测序项目，存在单样本污染风险。")

    if dnds_info and dnds_info.get("dN_dS") is not None:
        ratio = float(dnds_info["dN_dS"])
        if ratio <= 0.5:
            score += 20.0
            notes.append(f"强纯化选择信号（dN/dS={ratio}），支持真实编码功能。")
        elif ratio <= cfg.audit.max_dnds_purifying:
            score += 10.0
            notes.append(f"中度纯化选择信号（dN/dS={ratio}）。")
        else:
            score -= 15.0
            notes.append(f"缺乏纯化选择（dN/dS={ratio}），需警惕假基因或移码伪影。")

    score = max(0.0, min(100.0, score))
    if score >= 75:
        status = GateStatus.PASS
    elif score >= 45:
        status = GateStatus.WARN
    else:
        status = GateStatus.FAIL
    summary = (
        f"跨独立项目数={n_proj}（阈值≥{cfg.audit.min_independent_projects}）"
        + (f"，dN/dS={dnds_info.get('dN_dS')}" if dnds_info else "")
        + "。"
    )
    return GateResult(
        gate=3,
        name="演化保守性与选择压",
        status=status,
        score=score,
        summary=summary,
        metrics=res,
        notes=notes,
    )


def _gate4_structure_cross_check(
    inp: AuditInput,
    cfg: AppConfig,
    run_dir: Path,
    offline: bool,
) -> tuple[GateResult, list[str], Path | None]:
    protein = _load_protein(inp)
    cloud_jobs: list[str] = []
    artifacts: list[str] = []
    predicted_pdb: Path | None = None
    ext = inp.external_structure_metrics

    if protein:
        job_yaml = export_boltz2_job(
            out_dir=run_dir / "cloud_jobs",
            job_name=_slug(inp.target_id),
            protein_seq=protein,
            rna_seq=inp.rna_sequence,
            dna_seq=inp.dna_sequence if inp.dna_sequence and len(inp.dna_sequence) <= 200 else None,
            ligand_smiles=inp.ligand_smiles,
        )
        cloud_jobs.append(str(job_yaml))
        artifacts.append(str(job_yaml))
        artifacts.append(str(job_yaml.with_name(f"{_slug(inp.target_id)}.afserver.json")))

        if (
            not offline
            and not inp.structure_path
            and len(protein) <= cfg.audit.local_esmfold_max_len
        ):
            try:
                predicted_pdb = predict_esmfold_api(protein, run_dir / "structures" / f"{_slug(inp.target_id)}_esmfold.pdb")
                artifacts.append(str(predicted_pdb))
            except Exception:
                predicted_pdb = None

    if ext:
        iptm = ext.get("iptm")
        plddt = ext.get("plddt")
        passes = 0
        checks = 0
        if iptm is not None:
            checks += 1
            if iptm >= cfg.audit.iptm_pass:
                passes += 1
        if plddt is not None:
            checks += 1
            if plddt >= cfg.audit.plddt_pass:
                passes += 1
        if checks > 0 and passes == checks:
            status, score = GateStatus.PASS, 88.0
        elif passes > 0:
            status, score = GateStatus.WARN, 60.0
        else:
            status, score = GateStatus.FAIL, 30.0
        return (
            GateResult(
                gate=4,
                name="独立多模型结构交叉验证",
                status=status,
                score=score,
                summary=f"已载入外部结构指标（{json.dumps(ext)}），并导出云端复核任务包。",
                metrics={"external_metrics": ext, "protein_len": len(protein)},
                artifacts=artifacts,
            ),
            cloud_jobs,
            predicted_pdb,
        )

    if cloud_jobs:
        return (
            GateResult(
                gate=4,
                name="独立多模型结构交叉验证",
                status=GateStatus.PENDING_CLOUD,
                score=55.0,
                summary=(
                    f"已针对 {len(protein)} aa 蛋白导出 Boltz-2 YAML 与 AlphaFold Server JSON 任务包"
                    f"（适配本机 {cfg.audit.local_gpu_vram_gb} GB 显存）。"
                    + (" 已同步通过 ESMFold API 生成单体初筛结构。" if predicted_pdb else "")
                ),
                metrics={"protein_len": len(protein), "cloud_job_count": len(cloud_jobs)},
                artifacts=artifacts,
                notes=[
                    "请在 24 GB+ 云卡运行 `scripts/run_boltz2_cloud.sh`，或把 `.afserver.json` 上传至 AlphaFold Server。",
                    "拿到 ipTM/pLDDT 后写入输入 JSON 的 `external_structure_metrics` 即可回填自动判定。",
                ],
            ),
            cloud_jobs,
            predicted_pdb,
        )

    return (
        GateResult(
            gate=4,
            name="独立多模型结构交叉验证",
            status=GateStatus.SKIP,
            score=50.0,
            summary="未提供蛋白序列或外部结构打分，已跳过。",
        ),
        cloud_jobs,
        predicted_pdb,
    )


def _gate5_remote_homology(
    inp: AuditInput,
    cfg: AppConfig,
    run_dir: Path,
    fallback_pdb: Path | None,
    reverse_decoy: bool = True,
) -> GateResult:
    struct_path = Path(inp.structure_path) if inp.structure_path else fallback_pdb
    metrics: dict[str, Any] = {}
    artifacts: list[str] = []
    notes: list[str] = []

    if inp.rna_sequence:
        rna_res = run_rnafold(inp.rna_sequence)
        metrics["rna"] = rna_res
        if rna_res["engine"] == "RNAfold":
            notes.append(f"RNAfold MFE={rna_res['mfe_kcal_mol']} kcal/mol。")
        else:
            notes.append(f"未安装 RNAfold，内置反向重复扫描检出 {rna_res['hairpin_count']} 个发夹候选。")

    if struct_path and struct_path.exists() and inp.structure_db_path:
        st = via_align_status(cfg.paths.via_align_bin)
        if not st["ready"]:
            return GateResult(
                gate=5,
                name="远程同源结构与 RNA 验证",
                status=GateStatus.SKIP,
                score=50.0,
                summary="VIA-align 或 mkdssp(>=4.3) 未就绪，无法执行本地结构比对。",
                metrics={"via_align_status": st, **metrics},
                notes=["运行 `scripts/setup_tools.sh` 或安装 `dssp` 后重试。"],
            )
        out_tsv = run_dir / "structures" / "via_align_hits.tsv"
        hits = run_via_align(
            query_path=struct_path,
            target_path=Path(inp.structure_db_path),
            out_tsv=out_tsv,
            via_align_bin=cfg.paths.via_align_bin,
        )
        artifacts.append(str(out_tsv))
        non_self = [h for h in hits if h["query"] != h["target"]]
        top = non_self[:10]
        metrics["via_align_top_hits"] = top
        if top:
            best = top[0]
            z = best.get("z") or 0.0
            spz = best.get("score_plus_z") or 0.0
            if spz >= cfg.audit.via_align_score_plus_z_strong or z >= cfg.audit.via_align_z_strong:
                status, score = GateStatus.PASS, 88.0
            elif spz >= cfg.audit.via_align_score_plus_z_maybe or z >= 4.0:
                status, score = GateStatus.WARN, 65.0
            else:
                status, score = GateStatus.WARN, 45.0
            summary = (
                f"VIA-align 命中 {len(non_self)} 条非自身结构；最优 `{best['target']}` "
                f"(z={best.get('z')}, score+z={best.get('score_plus_z')}, id={best.get('identity')}%, "
                f"rmsd={best.get('rmsd')})。"
            )
            if reverse_decoy:
                try:
                    rd = run_via_align_reverse_decoy(
                        query_path=struct_path,
                        target_path=Path(inp.structure_db_path),
                        work_dir=run_dir / "structures" / "reverse_decoy",
                        via_align_bin=cfg.paths.via_align_bin,
                        top_k=10,
                    )
                    metrics["reverse_decoy"] = rd
                    if rd.get("summary_tsv"):
                        artifacts.append(rd["summary_tsv"])
                    notes.append(f"反向骨架红队：{rd['summary']}")
                    if rd["overall_verdict"] == "LIKELY_ARTIFACT":
                        status, score = GateStatus.FAIL, 28.0
                    elif rd["overall_verdict"] == "GENUINE_FOLD_PREFERENCE":
                        score = min(96.0, score + 6.0)
                except Exception as exc:
                    notes.append(f"反向骨架红队跳过：{exc}")
            return GateResult(
                gate=5,
                name="远程同源结构与 RNA 验证",
                status=status,
                score=score,
                summary=summary,
                metrics=metrics,
                artifacts=artifacts,
                notes=notes,
            )

    if inp.rna_sequence:
        hc = int((metrics.get("rna") or {}).get("hairpin_count") or 0)
        mfe = (metrics.get("rna") or {}).get("mfe_kcal_mol")
        status = GateStatus.PASS if (mfe is not None and mfe <= -15) or hc >= 2 else GateStatus.WARN
        return GateResult(
            gate=5,
            name="远程同源结构与 RNA 验证",
            status=status,
            score=75.0 if status == GateStatus.PASS else 58.0,
            summary="已完成 RNA 二级结构/发夹初筛（未指定 VIA-align 目标库）。",
            metrics=metrics,
            notes=notes,
        )

    return GateResult(
        gate=5,
        name="远程同源结构与 RNA 验证",
        status=GateStatus.SKIP,
        score=50.0,
        summary="未同时提供结构文件与目标比对库，也未提供 RNA 序列。",
        metrics={"via_align_ready": via_align_status(cfg.paths.via_align_bin)["ready"]},
    )


def _gate6_stability_and_controls(inp: AuditInput) -> GateResult:
    ext = inp.external_structure_metrics
    wt_aff = ext.get("wt_affinity_kcal")
    mut_aff = ext.get("mut_affinity_kcal")
    if wt_aff is not None and mut_aff is not None:
        ddg = mut_aff - wt_aff
        if ddg >= 1.5:
            status, score = GateStatus.PASS, 90.0
            summary = f"丙氨酸突变对照显示结合能显著削弱（ΔΔG={ddg:+.2f} kcal/mol），支持活性位点特异性。"
        elif ddg >= 0.5:
            status, score = GateStatus.WARN, 62.0
            summary = f"突变对照影响温和（ΔΔG={ddg:+.2f} kcal/mol），建议补充短时 MD（OpenMM）。"
        else:
            status, score = GateStatus.FAIL, 28.0
            summary = f"关键位点突变未削弱结合（ΔΔG={ddg:+.2f} kcal/mol），警惕非特异性对接假阳性。"
        return GateResult(
            gate=6,
            name="稳定性与阴性对照",
            status=status,
            score=score,
            summary=summary,
            metrics={"wt_affinity_kcal": wt_aff, "mut_affinity_kcal": mut_aff, "ddg": round(ddg, 3)},
        )
    return GateResult(
        gate=6,
        name="稳定性与阴性对照",
        status=GateStatus.PENDING_CLOUD,
        score=50.0,
        summary="待在云端 GPU 执行短时 OpenMM 分子动力学（50–100 ns）及关键催化残基丙氨酸突变对照。",
        notes=[
            "若使用 Boltz-2：分别跑野生型与催化三联体/口袋突变体，回填 `wt_affinity_kcal` 与 `mut_affinity_kcal`。"
        ],
    )


def _synthesize_verdict(
    inp: AuditInput,
    gates: list[GateResult],
    router: LLMRouter,
) -> tuple[AuditVerdict, float, str, str]:
    scored = [g for g in gates if g.status not in (GateStatus.SKIP,)]
    overall = round(sum(g.score for g in scored) / max(1, len(scored)), 1) if scored else 50.0
    fail_cnt = sum(1 for g in gates if g.status == GateStatus.FAIL)

    if fail_cnt >= 2 or (fail_cnt >= 1 and overall < 50):
        verdict = AuditVerdict.LIKELY_ARTIFACT
    elif fail_cnt == 0 and overall >= 72:
        verdict = AuditVerdict.STRONG_SUPPORT
    else:
        verdict = AuditVerdict.UNCERTAIN

    payload = {
        "title": inp.title,
        "claim": inp.claim,
        "overall_score": overall,
        "verdict": verdict.value,
        "gates": [g.model_dump() for g in gates],
    }
    sys_prompt = (
        "你是严谨的计算分子生物学独立审稿人。根据 6 关干实验审计结果，输出简洁中文 JSON："
        '{"synthesis": "150字内综合裁决说明", "recommended_wet_experiment": "1个最省钱、最能一锤定音的决定性湿实验设计（含阳性/阴性对照）"}。'
    )
    llm_out = None
    try:
        llm_out = router.complete_json("critic", sys_prompt, json.dumps(payload, ensure_ascii=False))
    except Exception:
        llm_out = None

    if isinstance(llm_out, dict) and llm_out.get("synthesis"):
        return (
            verdict,
            overall,
            str(llm_out["synthesis"]),
            str(llm_out.get("recommended_wet_experiment") or ""),
        )

    passed = [f"G{g.gate}" for g in gates if g.status == GateStatus.PASS]
    warned = [f"G{g.gate}" for g in gates if g.status == GateStatus.WARN]
    failed = [f"G{g.gate}" for g in gates if g.status == GateStatus.FAIL]
    synthesis = (
        f"（启发式综合）加权均分 {overall}/100，裁决为 `{verdict.value}`。"
        f"通过：{passed or '无'}；警示：{warned or '无'}；未通过：{failed or '无'}。"
        "如存在 SKIP/PENDING_CLOUD 关卡，请补充序列、独立 BioProject 或回填云端 Boltz-2 指标后复审。"
    )
    wet = (
        "合成目标序列的野生型与关键位点突变体（阴性对照），"
        "优先在无细胞表达体系（cell-free PURE/extract）中做单管功能测定，并同步设置已报道同类系统的阳性对照。"
    )
    return verdict, overall, synthesis, wet


def run_audit(
    inp: AuditInput,
    cfg: AppConfig,
    router: LLMRouter,
    offline: bool = False,
    enabled_gates: set[int] | None = None,
    run_id: str | None = None,
    reverse_decoy: bool = True,
) -> AuditReport:
    rid = run_id or make_run_id(f"audit_{_slug(inp.target_id)}")
    run_dir = cfg.paths.runs_dir / "audits" / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    active = enabled_gates or {1, 2, 3, 4, 5, 6}

    gates: list[GateResult] = []
    cloud_jobs: list[str] = []
    fallback_pdb: Path | None = None

    if 1 in active:
        gates.append(_gate1_literature(inp, cfg, offline=offline))
    if 2 in active:
        gates.append(_gate2_contamination(inp, cfg))
    if 3 in active:
        gates.append(_gate3_conservation(inp, cfg))
    if 4 in active:
        g4, cloud_jobs, fallback_pdb = _gate4_structure_cross_check(inp, cfg, run_dir, offline=offline)
        gates.append(g4)
    if 5 in active:
        gates.append(
            _gate5_remote_homology(
                inp, cfg, run_dir, fallback_pdb=fallback_pdb, reverse_decoy=reverse_decoy
            )
        )
    if 6 in active:
        gates.append(_gate6_stability_and_controls(inp))

    dna_seq = _load_dna(inp)
    signal_profile: dict[str, Any] = {}
    redteam: dict[str, Any] = {}
    if dna_seq and len(dna_seq) >= 120:
        signal_profile = analyze_dna_signal(dna_seq)
        redteam = redteam_dna_sequence(dna_seq, n_markov=12)

    bayesian = compute_bayesian_audit(inp, gates, redteam=redteam or None)
    verdict, overall, synthesis, wet = _synthesize_verdict(inp, gates, router)
    report = AuditReport(
        run_id=rid,
        target_id=inp.target_id,
        title=inp.title,
        claim=inp.claim,
        offline=offline,
        llm_mode=router.effective_mode("critic"),
        verdict=verdict,
        overall_score=overall,
        gates=gates,
        bayesian=bayesian,
        signal_profile=signal_profile,
        redteam=redteam,
        outcome_note=inp.outcome_note,
        synthesis=synthesis,
        recommended_wet_experiment=wet,
        cloud_jobs=cloud_jobs,
        report_dir=str(run_dir),
    )
    (run_dir / "input.json").write_text(inp.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
