"""Unified CLI for Conjecture Lab (catalog, audit, discovery, resonance, signal, redteam, pitch, observatory)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import __version__
from .audit.pipeline import run_audit
from .audit.pitch import write_grant_pitch
from .audit.reporter import write_audit_markdown
from .catalog import conjecture_to_audit_input, fetch_conjecture_detail, sync_all_details, sync_catalog
from .config import load_config, load_profile
from .db import LabDB
from .discovery.calibrate import run_calibration
from .discovery.resonance import build_resonance_graph, write_resonance_outputs
from .discovery.runner import run_discovery
from .llm import LLMRouter, make_run_id
from .mcp_server import (
    MCP_PROTOCOL_VERSION,
    TOOL_DEFINITIONS,
    _pick_tasks_compat,
    run_stdio_server,
    tool_analyze_signal,
    tool_get_network_status,
    tool_list_open_tasks,
)
from .models import AuditInput, LeadStatus
from .network.ledger import rebuild_ledger
from .network.pack import detect_github_user, pack_receipt, submit_receipt_pr
from .network.registry import RegistryRefreshError, generate_registry, load_registry, pick_next_tasks
from .network.runner import auto_run_task, claim_task_issue
from .network.schema import TASK_SPECS
from .network.verify import load_all_receipts, verify_all_receipts, verify_receipt_file
from .opportunity import build_opportunity_map, write_opportunity_outputs
from .org import current_repo_slug, migrate_org_slug
from .tools.info_theory import analyze_dna_signal
from .tools.redteam import redteam_dna_sequence
from .tools.sequence import read_fasta
from .tools.struct_redteam import run_via_align_reverse_decoy
from .tools.structure import via_align_status
from .viz.observatory import generate_observatory

app = typer.Typer(help="Conjecture Lab：方向 2 干实验六关审计 + 方向 1 迷你 AI 科学发现机 + 研究舱")
catalog_app = typer.Typer(help="同步与检索官方 conjectures.claude.com 目录")
audit_app = typer.Typer(help="方向 2：干实验六关独立审计 + 贝叶斯证伪")
discover_app = typer.Typer(help="方向 1：四层迷你 AI 科学发现机 + 共振图谱")
obs_app = typer.Typer(help="离线单文件交互式 HTML5 研究舱")
net_app = typer.Typer(help="GitHub-native 分布式协作网络（认领微任务、一键运行、打包回执、验票、账本与 PR）")
org_app = typer.Typer(help="LBD 组织配置与 GitHub Organization 一键迁移")

app.add_typer(catalog_app, name="catalog")
app.add_typer(audit_app, name="audit")
app.add_typer(discover_app, name="discover")
app.add_typer(obs_app, name="observatory")
app.add_typer(net_app, name="net")
app.add_typer(org_app, name="org")

console = Console()


@app.command()
def mcp(
    list_tools: bool = typer.Option(False, "--list-tools", help="以 JSON 打印 MCP 工具目录后退出"),
) -> None:
    """启动零依赖 stdio MCP Server（JSON-RPC 2.0），供 Claude Code / Cursor / Antigravity / Codex 调用。"""
    cfg = load_config()
    if list_tools:
        payload = {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "serverInfo": {"name": "conjecture-lab", "version": __version__},
            "tool_count": len(TOOL_DEFINITIONS),
            "tools": TOOL_DEFINITIONS,
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    run_stdio_server(cfg)


@app.command()
def quickstart(
    json_out: bool = typer.Option(False, "--json", help="输出纯 JSON 供脚本或 AI Agent 消费"),
) -> None:
    """30 秒离线起手式：检查核心就绪、运行 8bp FFT 演示、推荐前 3 个数据就绪的 CPU 微任务与 MCP 配置。"""
    cfg = load_config()
    va = via_align_status(cfg.paths.via_align_bin)
    conj_cnt = 0
    if cfg.paths.db.exists():
        try:
            with LabDB(cfg.paths.db) as db:
                conj_cnt = db.count_conjectures()
        except Exception:
            conj_cnt = 0
    net_status = tool_get_network_status(cfg, {})
    signal_demo = tool_analyze_signal(cfg, {"sample": "alien_8bp"})
    ready_tasks = tool_list_open_tasks(
        cfg,
        {"hardware": "cpu", "task_type": "T3_dnds_phylo", "limit": 3, "ready_only": True},
    )["tasks"]
    if not ready_tasks:
        ready_tasks = tool_list_open_tasks(cfg, {"hardware": "cpu", "limit": 3, "ready_only": True})["tasks"]

    mcp_snippet = {
        "mcpServers": {
            "conjecture-lab": {
                "command": "conjecture-lab",
                "args": ["mcp"],
            }
        }
    }
    payload = {
        "version": __version__,
        "readiness": {
            "project_root": str(cfg.root),
            "duckdb_exists": cfg.paths.db.exists(),
            "conjectures_cached": conj_cnt,
            "total_tasks": net_status["stats"]["total_tasks"],
            "ready_cpu_t3_count": net_status["ready_cpu_t3_count"],
            "via_align_ready": bool(va.get("ready")),
        },
        "signal_demo": signal_demo,
        "recommended_cpu_tasks": ready_tasks,
        "mcp_config": mcp_snippet,
        "next_commands": [
            "conjecture-lab net status",
            "conjecture-lab net next --hardware cpu --ready-only",
            "conjecture-lab mcp --list-tools",
        ]
        + ([ready_tasks[0]["commands"]["run"]] if ready_tasks else []),
    }
    if json_out:
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return

    fft = signal_demo["fft"]
    console.print(f"[bold green]Conjecture Lab v{__version__} Quickstart[/bold green] (offline, zero-GPU)")
    console.print(
        f"  就绪状态: DuckDB 猜想={conj_cnt} | 微任务={net_status['stats']['total_tasks']} | "
        f"数据就绪 CPU T3={net_status['ready_cpu_t3_count']} | "
        f"VIA-align={'OK' if va.get('ready') else 'OPTIONAL'}"
    )
    psnr = fft.get("period_snr") or {}
    console.print(
        f"  8bp 信号演示 ({signal_demo['sequence_id']}, {signal_demo['length_bp']} bp): "
        f"8bp SNR={psnr.get(8, psnr.get('8', 0.0))}, 主导谐波={fft.get('dominant_period')}bp (SNR={fft.get('dominant_snr')}), "
        f"3bp SNR={fft.get('snr_3bp')}, LZMA={signal_demo['lzma_ratio']}",
        markup=False,
    )
    table = Table(title="Top 3 Data-Ready CPU Micro-Tasks")
    for col in ("Task ID", "Track", "Status", "BP/SRR", "Pts", "Title"):
        table.add_column(col)
    for t in ready_tasks:
        table.add_row(
            t["task_id"],
            t["meta_cluster"] or "-",
            t["status"],
            f"{t['bioproject_count']}/{t['srr_count']}",
            str(t["points"]),
            t["title"][:44],
        )
    console.print(table)
    if ready_tasks:
        console.print(f"\n[cyan]立即开跑[/cyan]: {escape(ready_tasks[0]['commands']['run'])}")
    console.print("\n[cyan]MCP 配置片段 (Claude Code / Cursor / Antigravity / Codex)[/cyan]:")
    console.print(json.dumps(mcp_snippet, indent=2), markup=False)


@app.command()
def doctor() -> None:
    """检查本地工具链（VIA-align、mkdssp、MMseqs2、RNAfold）、LLM 路由与数据库状态。"""
    cfg = load_config()
    cfg.ensure_dirs()
    router = LLMRouter(cfg)
    va = via_align_status(cfg.paths.via_align_bin)
    with LabDB(cfg.paths.db) as db:
        conj_cnt = db.count_conjectures()
        audits_cnt = len(db.list_audits(limit=1000))
        runs = db.lead_summary_by_run()

    table = Table(title="Conjecture Lab Doctor")
    table.add_column("组件")
    table.add_column("状态")
    table.add_column("详情")
    table.add_row("项目根目录", "OK", str(cfg.root))
    table.add_row("DuckDB", "OK", f"{cfg.paths.db} (猜想={conj_cnt}, 审计={audits_cnt}, 发现轮次={len(runs)})")
    table.add_row("via-align", "OK" if va["via_align"] else "MISSING", va["via_align"] or "运行 scripts/setup_tools.sh")
    table.add_row("mkdssp (>=4.3)", "OK" if va["mkdssp"] else "MISSING", va["mkdssp"] or "conda-forge dssp 或 apt install dssp")
    table.add_row("mmseqs2 (可选)", "OK" if shutil.which("mmseqs") else "OPTIONAL", shutil.which("mmseqs") or "未安装")
    table.add_row("foldseek (可选)", "OK" if shutil.which("foldseek") else "OPTIONAL", shutil.which("foldseek") or "未安装")
    table.add_row("RNAfold (可选)", "OK" if shutil.which("RNAfold") else "OPTIONAL", shutil.which("RNAfold") or "自动回退内置发夹扫描")
    for tier in ("explorer", "investigator", "critic"):
        tcfg = cfg.tier(tier)  # type: ignore[arg-type]
        eff = router.effective_mode(tier)  # type: ignore[arg-type]
        table.add_row(f"LLM ({tier})", eff.upper(), f"{tcfg.provider} / {tcfg.model}")
    console.print(table)


@app.command()
def signal(
    input_fasta: Path = typer.Option(..., "--input", help="输入 DNA/RNA FASTA 文件"),
    window: int = typer.Option(1000, help="压缩滑窗长度"),
    step: int = typer.Option(500, help="压缩滑窗步长"),
    save: bool = typer.Option(True, help="是否保存 JSON 到 data/runs/signals/ 供研究舱示波器加载"),
) -> None:
    """运行信息论 + Voss FFT 周期谱 + PR2 破缺 + 红队反事实盲测。"""
    cfg = load_config()
    cfg.ensure_dirs()
    entries = read_fasta(input_fasta.resolve())
    if not entries:
        console.print("[red]FASTA 文件为空。[/red]")
        raise typer.Exit(1)
    for ent in entries[:5]:
        sp = analyze_dna_signal(ent.sequence, window=window, step=step)
        rt = redteam_dna_sequence(ent.sequence, n_markov=12)
        hotspot_rt: dict[str, object] = {}
        hotspot_coords = ""
        if len(ent.sequence) > 8000:
            pts = (sp.get("compression_curve") or {}).get("points") or []
            if pts:
                best_pt = min(pts, key=lambda p: float(p.get("self_ratio", 1.0)))
                mid = (int(best_pt["start"]) + int(best_pt["end"])) // 2
                h_start = max(0, mid - 2000)
                h_end = min(len(ent.sequence), h_start + 4000)
                hotspot_coords = f"{h_start}..{h_end}"
                hotspot_rt = redteam_dna_sequence(ent.sequence[h_start:h_end], n_markov=12)
        fft = sp["fft"]
        console.print(f"[bold]{escape(ent.id)}[/bold] ({len(ent.sequence)} bp)")
        console.print(
            f"  FFT: 主导周期={fft.get('dominant_period')}bp (SNR={fft.get('dominant_snr')}), "
            f"3bp={fft.get('snr_3bp')}, 最强非三联体={fft.get('best_non3_period')}bp "
            f"(SNR={fft.get('best_non3_snr')}, ratio={fft.get('non3_to_3_ratio')})",
            markup=False,
        )
        console.print(
            f"  压缩/PR2: LZMA={sp['lzma_ratio']}, PR2={sp['pr2']['pr2_bias']}, CGR_occ={sp['cgr']['cgr_occupancy']}",
            markup=False,
        )
        console.print(f"  红队盲测 (前8kb基线): {'PASS' if rt.get('passed') else 'FAIL'} — {rt.get('summary')}", markup=False)
        if hotspot_rt and hotspot_coords:
            console.print(
                f"  红队盲测 (最异常热点 {hotspot_coords}): {'PASS' if hotspot_rt.get('passed') else 'FAIL'} — {hotspot_rt.get('summary')}",
                markup=False,
            )
        for fl in sp["flags"]:
            console.print(f"  [yellow]FLAG:[/yellow] {escape(fl)}")
        if save:
            out_dir = cfg.paths.runs_dir / "signals"
            out_dir.mkdir(parents=True, exist_ok=True)
            safe = "".join(c if c.isalnum() or c in "_-." else "_" for c in ent.id)[:40]
            out_p = out_dir / f"{safe}.json"
            payload = {
                "name": ent.id,
                "signal": sp,
                "redteam": rt,
                "hotspot_coords": hotspot_coords,
                "hotspot_redteam": hotspot_rt,
            }
            out_p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            console.print(f"  已保存示波器数据：{out_p}", markup=False)


@app.command()
def pitch(
    conjecture_id: Optional[str] = typer.Option(None, "--id", help="官方猜想 ID（如 22）"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="指定已有审计 run_id"),
    sender: str = typer.Option("[Your Name]", help="邮件署名"),
) -> None:
    """基于审计报告与贝叶斯 bits/$ 计划，生成 PI 中英文合作冷邮件与 12 万美元 Grant 申请书骨架。"""
    cfg = load_config()
    with LabDB(cfg.paths.db) as db:
        rep = db.get_audit_report(run_id=run_id, target_id=f"conj_{conjecture_id}" if conjecture_id else None)
    if not rep:
        console.print("[red]未找到对应审计记录，请先运行 `conjecture-lab audit run`。[/red]")
        raise typer.Exit(1)
    out = write_grant_pitch(rep, sender_name=sender)
    console.print(f"[green]已生成联合合作信与 Grant 骨架[/green]：{escape(str(out))}")


@app.command("struct-redteam")
def struct_redteam(
    query: Path = typer.Option(..., "--query", help="查询蛋白结构（PDB / mmCIF / .gz）"),
    target: Path = typer.Option(..., "--target", help="目标蛋白文件、目录或 VIA-align 数据库"),
    out_dir: Optional[Path] = typer.Option(None, help="输出目录（默认 data/runs/struct_redteam/<run_id>）"),
    chain: Optional[str] = typer.Option(None, help="可选：指定链 ID"),
    mirror: bool = typer.Option(True, "--mirror/--no-mirror", help="是否同时运行手性镜像骨架对照"),
    min_z_margin: float = typer.Option(2.5, help="判定非伪影所需的最小 ΔZ = z_fwd - z_rev"),
    top_k: int = typer.Option(15, help="最多评估前 K 条非自身命中"),
    threads: int = typer.Option(4, help="VIA-align 线程数"),
) -> None:
    """VIA-align 反向骨架（retro-backbone）与手性镜像红队对照，拦截纯螺旋/重复假阳性。"""
    cfg = load_config()
    cfg.ensure_dirs()
    work = out_dir or (cfg.paths.runs_dir / "struct_redteam" / make_run_id("srd"))
    res = run_via_align_reverse_decoy(
        query_path=query.resolve(),
        target_path=target.resolve(),
        work_dir=work,
        via_align_bin=cfg.paths.via_align_bin,
        chain_id=chain,
        include_mirror=mirror,
        min_z_margin=min_z_margin,
        top_k=top_k,
        threads=threads,
    )
    console.print(f"[bold green]结构红队完成[/bold green]：{escape(res['summary'])}")
    if res.get("summary_tsv"):
        console.print(f"增强 TSV：{escape(res['summary_tsv'])}")
    table = Table(title=f"Reverse-Backbone Red-Team ({res['n_evaluated']} hits)")
    for col in ("target", "z_fwd", "z_rev", "z_mir", "delta_z", "id%", "verdict"):
        table.add_column(col)
    for h in res["hits"]:
        table.add_row(
            str(h["target"]),
            str(h["z_fwd"]),
            str(h["z_rev_pair"]),
            str(h.get("z_mir_pair", "-")),
            f"{h['delta_z_pair']:+.2f}",
            str(h.get("identity", "-")),
            str(h["verdict"]),
        )
    console.print(table)


@app.command()
def resonance(
    top_edges: int = typer.Option(220, help="保留的最强共振边数"),
    min_score: float = typer.Option(0.22, help="最小惊喜分阈值"),
    cross_only: bool = typer.Option(False, help="仅保留跨分区边"),
    blind_only: bool = typer.Option(False, help="仅保留官方未在 related 中列出的盲区边"),
    json_out: bool = typer.Option(False, "--json", help="输出纯 JSON 供脚本或 AI Agent 消费"),
) -> None:
    """在全量 270 条猜想上挖掘跨分区「隐秘共振」与「隐藏拼图（Meta-Conjectures）」。"""
    cfg = load_config()
    used_snapshot = False
    with LabDB(cfg.paths.db) as db:
        graph = build_resonance_graph(
            cfg,
            db,
            top_edges=top_edges,
            min_score=min_score,
            cross_section_only=cross_only,
            blind_spot_only=blind_only,
        )
    if graph.get("stats", {}).get("n_nodes", 0) == 0:
        snap_path = cfg.root / "docs" / "observatory_snapshot.json"
        if snap_path.exists():
            try:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
                snap_graph = snap.get("graph") if isinstance(snap, dict) else None
                if isinstance(snap_graph, dict) and snap_graph.get("nodes"):
                    edges = list(snap_graph.get("edges", []))
                    if cross_only:
                        edges = [e for e in edges if e.get("cross_section")]
                    if blind_only:
                        edges = [e for e in edges if e.get("blind_spot")]
                    graph = {
                        **snap_graph,
                        "edges": edges[:top_edges],
                    }
                    used_snapshot = True
            except Exception:
                pass
    out_dir = cfg.paths.runs_dir / "resonance"
    md_path: Path | None = None
    json_path: Path | None = None
    if not (cross_only or blind_only) and not used_snapshot:
        md_path, json_path = write_resonance_outputs(graph, out_dir)
    if json_out:
        payload = {
            "source": "snapshot" if used_snapshot else "live",
            "stats": graph["stats"],
            "report_md": str(md_path) if md_path else None,
            "report_json": str(json_path) if json_path else None,
            "meta_conjectures": graph["meta_conjectures"],
            "edges": graph["edges"],
        }
        typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    st = graph["stats"]
    console.print(
        f"[bold green]共振图谱生成完成[/bold green]：节点 {st['n_nodes']} | "
        f"强边 {st['n_edges_kept']}（跨分区 {st['n_cross_section_edges']}，盲区 {st['n_blind_spot_edges']}）| "
        f"Meta-Conjectures {st['n_meta_conjectures']}"
    )
    if md_path:
        console.print(f"报告：{escape(str(md_path))}")
    else:
        console.print("[dim]提示：带 --cross-only / --blind-only 过滤时未覆盖全量 resonance.json 缓存。[/dim]")
    for mc in graph["meta_conjectures"][:5]:
        ids = ", ".join(f"#{x}" for x in mc["member_ids"])
        console.print(f"  - {mc['meta_id']} [{ids}] ({' × '.join(mc['sections'])}) 锚点={mc['anchors']}", markup=False)


# ---------- Observatory ----------
@obs_app.command("build")
def obs_build(
    out_dir: Optional[Path] = typer.Option(None, help="输出目录（默认 data/runs/observatory）"),
) -> None:
    """一键生成零依赖单文件交互式 HTML5 研究舱（星图 + 贝叶斯模拟器 + FFT 示波器 + 陪审团）。"""
    cfg = load_config()
    cfg.ensure_dirs()
    with LabDB(cfg.paths.db) as db:
        html_path = generate_observatory(cfg, db, out_dir=out_dir)
    console.print(f"[bold green]交互式研究舱已生成[/bold green]：{escape(str(html_path))}")


# ---------- Catalog ----------
@catalog_app.command("sync")
def catalog_sync(
    local_index: Optional[Path] = typer.Option(None, help="可选：从本地已下载的 index.json 导入"),
) -> None:
    """从 conjectures.claude.com 同步全量 270 条公开猜想到 DuckDB。"""
    cfg = load_config()
    with LabDB(cfg.paths.db) as db:
        n, out_file = sync_catalog(cfg, db, local_index=local_index)
    console.print(f"[green]已同步 {n} 条官方猜想[/green] -> {escape(str(out_file))}")


@catalog_app.command("sync-details")
def catalog_sync_details(
    concurrency: int = typer.Option(6, help="并发下载数（1–16）"),
    limit: Optional[int] = typer.Option(None, help="仅缓存前 N 条（用于试跑）"),
    force: bool = typer.Option(False, help="强制覆盖已缓存文件"),
) -> None:
    """并发断点缓存全量 270 条猜想的完整 page.json（解锁共享 PRJNA 连线、铁证盲区与机会地图）。"""
    cfg = load_config()

    def _cb(done: int, total: int, cid: str, status: str) -> None:
        if done % 25 == 0 or done == total:
            console.print(f"  进度 {done}/{total} (最新 #{cid}: {status})", markup=False)

    with LabDB(cfg.paths.db) as db:
        st = sync_all_details(cfg, db, concurrency=concurrency, limit=limit, force=force, on_progress=_cb)
    console.print(
        f"[bold green]详情缓存完成[/bold green]：总计 {st['total']} | 新下载 {st['downloaded']} | "
        f"跳过已缓存 {st['skipped_cached']} | 失败 {st['failed']}"
    )


@catalog_app.command("opportunities")
def catalog_opportunities(
    status: Optional[str] = typer.Option(None, help="过滤状态：UNCLAIMED / CLAIMED / CONFIRMED / UNCACHED"),
    section: Optional[str] = typer.Option(None, help="按分区过滤"),
    limit: int = typer.Option(25, help="终端显示条数"),
    json_out: bool = typer.Option(False, "--json", help="输出纯 JSON 供脚本或 AI Agent 消费"),
) -> None:
    """生成「已认领机构 vs 无人区黄金靶子」机会地图。"""
    cfg = load_config()
    used_snapshot = False
    with LabDB(cfg.paths.db) as db:
        graph = build_resonance_graph(cfg, db, top_edges=220, min_score=0.22)
        meta_ids = {mid for mc in graph["meta_conjectures"] for mid in mc["member_ids"]}
        opp = build_opportunity_map(cfg, db, meta_member_ids=meta_ids)
    md: Path | None = None
    js: Path | None = None
    if opp.get("stats", {}).get("total", 0) == 0:
        snap_path = cfg.root / "docs" / "observatory_snapshot.json"
        if snap_path.exists():
            try:
                snap = json.loads(snap_path.read_text(encoding="utf-8"))
                snap_opp = snap.get("opportunity") if isinstance(snap, dict) else None
                if isinstance(snap_opp, dict) and snap_opp.get("entries"):
                    opp = snap_opp
                    used_snapshot = True
            except Exception:
                pass
    if not used_snapshot:
        md, js = write_opportunity_outputs(opp, cfg.paths.runs_dir / "opportunity")
    st = opp["stats"]
    rows = [
        e
        for e in opp["entries"]
        if (not status or e["outcome_status"] == status.upper())
        and (not section or e["section"].lower() == section.lower())
    ][:limit]
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "source": "snapshot" if used_snapshot else "live",
                    "stats": st,
                    "report_md": str(md) if md else None,
                    "report_json": str(js) if js else None,
                    "entries": rows,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    report_hint = str(md) if md else "docs/observatory_snapshot.json (bundled snapshot)"
    console.print(
        f"[bold green]机会地图已生成[/bold green]：已缓存 {st['cached']}/{st['total']} | "
        f"无人区 {st['unclaimed']} | 已认领 {st['claimed']} | 报告：{escape(report_hint)}"
    )
    table = Table(title=f"Opportunity Map ({len(rows)} shown)")
    for col in ("Score", "ID", "Status", "Section", "PRJ/SRR", "Title"):
        table.add_column(col)
    for e in rows:
        st_txt = e["outcome_status"] + (f" ({e['outcome_org'][:22]})" if e["outcome_org"] else "")
        table.add_row(str(e["opportunity_score"]), f"#{e['id']}", st_txt, e["section"], f"{e['bioproject_count']}/{e['srr_count']}", e["title"][:58])
    console.print(table)


@catalog_app.command("list")
def catalog_list(
    section: Optional[str] = typer.Option(None, help="按分区过滤，如 gene-editors / genetic-codes"),
    keyword: Optional[str] = typer.Option(None, "-k", help="按关键词搜索标题与主题"),
    limit: int = typer.Option(20, help="最多显示条数"),
) -> None:
    """列出或搜索本地已同步的官方猜想。"""
    cfg = load_config()
    with LabDB(cfg.paths.db) as db:
        items = db.query_conjectures(section=section, keyword=keyword, limit=limit)
    table = Table(title=f"Claude Conjectures ({len(items)} shown)")
    table.add_column("ID", justify="right")
    table.add_column("Section")
    table.add_column("Title")
    for c in items:
        table.add_row(c.id, c.section, c.title)
    console.print(table)


@catalog_app.command("show")
def catalog_show(
    conjecture_id: str = typer.Argument(..., help="猜想 ID，例如 4 或 31"),
    fetch_detail: bool = typer.Option(False, help="同时下载并缓存完整 page.json"),
) -> None:
    """查看单条猜想摘要与 URL。"""
    cfg = load_config()
    with LabDB(cfg.paths.db) as db:
        rec = db.get_conjecture(conjecture_id)
    if not rec:
        console.print(f"[red]未找到猜想 {escape(conjecture_id)}，请先执行 `conjecture-lab catalog sync`[/red]")
        raise typer.Exit(1)
    console.print(f"[bold]#{escape(rec.id)} {escape(rec.title)}[/bold]")
    console.print(f"Section: {rec.section} | Status: {rec.status} | URL: {rec.url}", markup=False)
    console.print(f"Topics: {', '.join(rec.topics[:10])}", markup=False)
    console.print(f"\n{rec.summary}", markup=False)
    if fetch_detail:
        detail = fetch_conjecture_detail(cfg, rec)
        console.print(f"\n[green]已缓存完整详情 JSON（{len(json.dumps(detail))} bytes）[/green]")


# ---------- Direction 2: Audit ----------
@audit_app.command("run")
def audit_run(
    conjecture_id: Optional[str] = typer.Option(None, "--id", help="官方猜想 ID（如 4 / 31）"),
    input_json: Optional[Path] = typer.Option(None, "--input", help="自定义 AuditInput JSON 文件"),
    dna_fasta: Optional[Path] = typer.Option(None, help="附加 DNA FASTA 路径"),
    protein_fasta: Optional[Path] = typer.Option(None, help="附加蛋白 FASTA 路径"),
    structure: Optional[Path] = typer.Option(None, help="附加结构文件（PDB/mmCIF）"),
    structure_db: Optional[Path] = typer.Option(None, help="VIA-align 目标结构目录或单文件"),
    gates: Optional[str] = typer.Option(None, help="仅运行指定关卡，例如 1,2,3"),
    offline: bool = typer.Option(False, help="离线模式（跳过外网文献/详情/ESMFold 请求）"),
    reverse_decoy: bool = typer.Option(True, "--reverse-decoy/--no-reverse-decoy", help="Gate 5 自动运行 VIA-align 反向骨架红队"),
    mode: Optional[str] = typer.Option(None, help="覆盖 LLM 模式：auto | llm | heuristic"),
) -> None:
    """运行方向 2 干实验六关审计 + 贝叶斯 bits/$ 证伪计划 + 红队盲测。"""
    cfg = load_config()
    cfg.ensure_dirs()
    router = LLMRouter(cfg, mode_override=mode)

    if input_json:
        inp = AuditInput.model_validate_json(input_json.read_text(encoding="utf-8"))
    elif conjecture_id:
        with LabDB(cfg.paths.db) as db:
            rec = db.get_conjecture(conjecture_id)
        if not rec:
            console.print(f"[red]未找到猜想 {escape(conjecture_id)}，请先同步目录或使用 --input。[/red]")
            raise typer.Exit(1)
        detail = {}
        try:
            detail = fetch_conjecture_detail(cfg, rec, offline=offline)
        except Exception as exc:
            console.print(f"[yellow]拉取详情 JSON 失败，使用索引卡片继续：{escape(str(exc))}[/yellow]")
        inp = conjecture_to_audit_input(rec, detail)
    else:
        console.print("[red]必须提供 --id 或 --input。[/red]")
        raise typer.Exit(2)

    if dna_fasta:
        inp.dna_fasta_path = str(dna_fasta.resolve())
    if protein_fasta:
        inp.protein_fasta_path = str(protein_fasta.resolve())
    if structure:
        inp.structure_path = str(structure.resolve())
    if structure_db:
        inp.structure_db_path = str(structure_db.resolve())

    enabled = {int(x.strip()) for x in gates.split(",") if x.strip()} if gates else None
    report = run_audit(inp, cfg, router, offline=offline, enabled_gates=enabled, reverse_decoy=reverse_decoy)
    md_path = write_audit_markdown(report)
    with LabDB(cfg.paths.db) as db:
        db.save_audit(report)

    b = report.bayesian
    b_str = f" | Bayesian {b.prior:.1%} → {b.posterior:.1%} (log10 BF={b.total_log10_bf:+.2f})" if b else ""
    console.print(f"[bold green]审计完成[/bold green]：{report.verdict.value} ({report.overall_score}/100){b_str}")
    if report.outcome_note:
        console.print(f"官方动态：{escape(report.outcome_note)}")
    console.print(f"Markdown 报告：{escape(str(md_path))}")
    for g in report.gates:
        console.print(f"  - G{g.gate} {g.name}: [{g.status.value}] {g.score:.1f} — {g.summary}", markup=False)
    if b and b.falsification_plan:
        top = b.falsification_plan[0]
        console.print(
            f"  [cyan]最优下一步（bits/$ 最高）[/cyan]：{escape(top.name)} "
            f"(~${top.cost_usd:.0f}, EIG={top.eig_bits:.3f}b, 若+→{top.posterior_if_pos:.1%}, 若-→{top.posterior_if_neg:.1%})"
        )


@audit_app.command("list")
def audit_list(limit: int = typer.Option(20)) -> None:
    """查看历史审计记录。"""
    cfg = load_config()
    with LabDB(cfg.paths.db) as db:
        rows = db.list_audits(limit=limit)
    table = Table(title="Audit Runs")
    for col in ("run_id", "target_id", "verdict", "overall_score", "created_at"):
        table.add_column(col)
    for r in rows:
        table.add_row(r["run_id"], r["target_id"], r["verdict"], str(r["overall_score"]), r["created_at"])
    console.print(table)


# ---------- Direction 1: Discover ----------
@discover_app.command("run")
def discover_run(
    input_path: Path = typer.Option(..., "--input", help="输入文件（FASTA / VIA-align TSV / JSONL / CSV）"),
    profile: str = typer.Option("phage_gazing", "--profile", help="预设名或 YAML 路径"),
    run_id: Optional[str] = typer.Option(None, help="指定 run_id 以断点续跑"),
    max_windows: Optional[int] = typer.Option(None, help="覆盖层 1 Explorer 最大处理数"),
    max_investigate: Optional[int] = typer.Option(None, help="覆盖层 2 Investigator 最大处理数"),
    max_critic: Optional[int] = typer.Option(None, help="覆盖层 3 陪审团最大处理数"),
    offline: bool = typer.Option(False, help="离线模式（跳过外网文献检索）"),
    mode: Optional[str] = typer.Option(None, help="覆盖 LLM 模式：auto | llm | heuristic"),
) -> None:
    """运行方向 1 四层迷你 AI 科学发现机（含 FFT/LZMA 预筛、红队盲测与五席陪审团）。"""
    cfg = load_config()
    cfg.ensure_dirs()
    prof = load_profile(profile, root=cfg.root)
    router = LLMRouter(cfg, mode_override=mode)
    with LabDB(cfg.paths.db) as db:
        res = run_discovery(
            input_path=input_path.resolve(),
            profile=prof,
            cfg=cfg,
            db=db,
            router=router,
            offline=offline,
            run_id=run_id,
            max_windows=max_windows,
            max_investigate=max_investigate,
            max_critic=max_critic,
        )
    console.print(
        f"[bold green]发现完成[/bold green]：{escape(res['run_id'])} | "
        f"预筛 {res['prescreened']} → 提名 {res['total_leads']} → 通过 {res['passed']} → 淘汰 {res['rejected']}"
    )
    console.print(f"简报：{escape(res['digest_md'])}")


@discover_app.command("runs")
def discover_runs() -> None:
    """查看所有发现轮次的漏斗统计。"""
    cfg = load_config()
    with LabDB(cfg.paths.db) as db:
        rows = db.lead_summary_by_run()
    table = Table(title="Discovery Runs")
    for col in ("run_id", "profile", "total", "raw", "enriched", "passed", "rejected", "verified"):
        table.add_column(col)
    for r in rows:
        table.add_row(*[str(r[c]) for c in ("run_id", "profile", "total", "raw", "enriched", "passed", "rejected", "verified")])
    console.print(table)


@discover_app.command("leads")
def discover_leads(
    run_id: Optional[str] = typer.Option(None),
    status: Optional[LeadStatus] = typer.Option(None),
    limit: int = typer.Option(30),
) -> None:
    """查看发现线索列表。"""
    cfg = load_config()
    with LabDB(cfg.paths.db) as db:
        items = db.get_leads(run_id=run_id, status=status, limit=limit)
    table = Table(title=f"Discovery Leads ({len(items)})")
    for col in ("lead_id", "status", "score", "type", "title"):
        table.add_column(col)
    for ld in items:
        table.add_row(ld.lead_id, ld.status.value, f"{ld.final_score:.0f}", ld.anomaly_type, ld.title)
    console.print(table)


@discover_app.command("calibrate")
def discover_calibrate(
    dataset: Path = typer.Option(..., "--dataset", help="正负标注校准集 JSON"),
    mode: Optional[str] = typer.Option(None, help="auto | llm | heuristic"),
) -> None:
    """使用正负样本校准层 3 五席陪审团 Rubric。"""
    cfg = load_config()
    router = LLMRouter(cfg, mode_override=mode)
    res = run_calibration(
        dataset_path=dataset.resolve(),
        router=router,
        pass_score=cfg.discovery.critic_pass_score,
        veto_enabled=cfg.discovery.skeptic_veto_enabled,
    )
    console.print(
        f"[bold]校准结果[/bold]：accuracy={res['accuracy']} | precision={res['precision']} | "
        f"recall={res['recall']} (TP={res['tp']}, FP={res['fp']}, TN={res['tn']}, FN={res['fn']})"
    )
    for d in res["details"]:
        console.print(f"  - {d['id']}: true={d['label']} pred={d['predicted']} score={d['score']} veto={d['veto_reasons']}", markup=False)


# ---------- Network (GitHub-native decentralized micro-bounties) ----------
@net_app.command("init")
def net_init(
    steward: str = typer.Option("liubendou", help="初始 Steward GitHub handle"),
    reset_status: bool = typer.Option(False, help="是否重置已有任务状态为 OPEN"),
) -> None:
    """从本地 DuckDB 目录生成 network/registry.jsonl（270×6=1,620 微任务）与治理文件。"""
    cfg = load_config()
    net_dir = cfg.root / "network"
    # Validate and generate the registry before touching governance or ledger files.
    try:
        with LabDB(cfg.paths.db) as db:
            tasks, reg_path = generate_registry(cfg, db, keep_existing_status=not reset_status)
    except RegistryRefreshError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    net_dir.mkdir(parents=True, exist_ok=True)
    (net_dir / "receipts").mkdir(exist_ok=True)
    for fname, default in (
        ("stewards.json", [steward]),
        ("track_leads.json", []),
        ("accepted_disputes.json", []),
        ("bonus_awards.json", []),
    ):
        fp = net_dir / fname
        if not fp.exists():
            fp.write_text(json.dumps(default, indent=2) + "\n", encoding="utf-8")
    keep = net_dir / "receipts" / ".gitkeep"
    if not keep.exists():
        keep.write_text("", encoding="utf-8")

    ledger = rebuild_ledger(
        net_dir,
        cfg.root,
        write_files=True,
        repo_slug=cfg.org.repo_slug,
        consortium_name=cfg.org.consortium_name,
    )
    console.print(
        f"[bold green]协作网络已初始化[/bold green]：{len(tasks)} 个微任务 -> {escape(str(reg_path))}"
    )
    console.print(
        f"已同步 ledger.json / CONTRIBUTORS.md / CITATION.cff（Stewards={steward}, 贡献者={ledger['stats']['total_contributors']}）。",
        markup=False,
    )


@net_app.command("status")
def net_status(
    json_out: bool = typer.Option(False, "--json", help="输出纯 JSON 供脚本或 AI Agent 消费"),
) -> None:
    """查看协作网络账本进度、硬件可用任务数与活跃 META Track 概览。"""
    cfg = load_config()
    data = tool_get_network_status(cfg, {})
    if json_out:
        typer.echo(json.dumps(data, ensure_ascii=False, indent=2))
        return
    st = data["stats"]
    hw = data["open_by_hardware"]
    console.print(
        f"[bold green]Conjecture Lab Network Status[/bold green] ({escape(data['repo'])})"
    )
    console.print(
        f"  总任务={st['total_tasks']} | OPEN={st['open']} | SUBMITTED={st['submitted']} | "
        f"VERIFIED={st['verified']} | DISPUTED={st['disputed']} | 回执={st['total_receipts']} | "
        f"贡献者={st['total_contributors']} ({st['completion_pct']}%)"
    )
    console.print(
        f"  可领任务 (按硬件): cpu={hw.get('cpu', 0)} | gpu_8gb={hw.get('gpu_8gb', 0)} | "
        f"gpu_24gb={hw.get('gpu_24gb', 0)} | 数据就绪 CPU T3={data['ready_cpu_t3_count']}"
    )
    tracks = data.get("by_track") or {}
    if tracks:
        active = sorted(
            tracks.items(),
            key=lambda kv: (kv[1].get("verified", 0) + kv[1].get("submitted", 0), kv[1].get("total", 0)),
            reverse=True,
        )[:6]
        t_table = Table(title="Top Active META Tracks")
        for col in ("Track", "Total", "Submitted", "Verified", "Disputed"):
            t_table.add_column(col)
        for tid, info in active:
            t_table.add_row(
                tid,
                str(info.get("total", 0)),
                str(info.get("submitted", 0)),
                str(info.get("verified", 0)),
                str(info.get("disputed", 0)),
            )
        console.print(t_table)


@net_app.command("next")
def net_next(
    hardware: str = typer.Option("cpu", "--hardware", "--gpu", help="你的硬件上限：cpu | gpu_8gb | gpu_24gb"),
    task_type: Optional[str] = typer.Option(None, "--type", help="指定微任务类型，如 T5_via_decoy"),
    section: Optional[str] = typer.Option(None, help="按分区过滤"),
    track: Optional[str] = typer.Option(None, "--track", help="按 META 拼图抱团过滤，如 META-02"),
    mode: str = typer.Option("any", help="any | open（首发） | replicate（复现） | dispute（仲裁）"),
    user: Optional[str] = typer.Option(None, help="排除自己已提交过的任务"),
    limit: int = typer.Option(12, help="返回条数"),
    ready_only: bool = typer.Option(False, "--ready-only", help="优先筛选已有充足缓存数据的任务（如 T3 至少 2 个 BioProject）"),
    json_out: bool = typer.Option(False, "--json", help="输出纯 JSON 供脚本或 AI Agent 消费"),
) -> None:
    """按硬件能力、META Track 与 bits/$ 优先级挑出最值得做的开放微任务。"""
    cfg = load_config()
    tasks = load_registry(cfg.root / "network" / "registry.jsonl")
    if not tasks:
        console.print("[red]未找到 network/registry.jsonl，请先运行 `conjecture-lab net init`。[/red]")
        raise typer.Exit(1)
    hw_norm = {"cpu": "cpu", "8gb": "gpu_8gb", "gpu_8gb": "gpu_8gb", "24gb": "gpu_24gb", "gpu_24gb": "gpu_24gb"}.get(
        hardware.lower(), "cpu"
    )
    if mode != "any" or section or user:
        picks = pick_next_tasks(
            tasks,
            hardware=hw_norm,  # type: ignore[arg-type]
            task_type=task_type,  # type: ignore[arg-type]
            section=section,
            track=track,
            mode=mode,
            exclude_user=user,
            limit=limit,
            ready_only=ready_only,
            opportunity_map_path=cfg.paths.runs_dir / "opportunity" / "opportunity_map.json",
        )
    else:
        picks = _pick_tasks_compat(
            tasks,
            hardware=hw_norm,  # type: ignore[arg-type]
            task_type=task_type,  # type: ignore[arg-type]
            track=track,
            limit=limit,
            ready_only=ready_only,
            opp_map_path=cfg.paths.runs_dir / "opportunity" / "opportunity_map.json",
        )
    if json_out:
        typer.echo(
            json.dumps(
                {
                    "hardware": hw_norm,
                    "mode": mode,
                    "ready_only": ready_only,
                    "count": len(picks),
                    "tasks": [
                        {
                            **t.model_dump(),
                            "hint": TASK_SPECS[t.task_type]["hint"],
                            "run_command": f"conjecture-lab net run --task {t.task_id}",
                        }
                        for t in picks
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    table = Table(title=f"Recommended Micro-Tasks (hw≤{hw_norm}, mode={mode}, {len(picks)} shown)")
    for col in ("Task ID", "Track", "Status", "HW", "Min", "Pts", "Prio", "Title"):
        table.add_column(col)
    for t in picks:
        table.add_row(t.task_id, t.meta_cluster or "-", t.status, t.hardware, str(t.est_minutes), str(t.points), str(t.priority), t.title[:44])
    console.print(table)
    if picks:
        first = picks[0]
        console.print(f"\n[cyan]起手提示 ({first.task_type})[/cyan]：{escape(TASK_SPECS[first.task_type]['hint'])}")
        console.print(f"30秒一键运行：`conjecture-lab net run --task {first.task_id}`", markup=False)


@net_app.command("run")
def net_run(
    task_id: str = typer.Option(..., "--task", help="微任务 ID，如 conj_4__T1_lit_audit"),
    user: Optional[str] = typer.Option(None, "--user", help="GitHub 用户名（留空自动检测）"),
    orcid: str = typer.Option("", help="你的 ORCID，如 0000-0000-0000-000X"),
    display_name: str = typer.Option("", help="论文署名显示名"),
    affiliation: str = typer.Option("", help="所属单位或 Independent"),
    hardware_used: str = typer.Option("", help="运行硬件描述"),
    dna_fasta: Optional[Path] = typer.Option(None, help="附加 DNA FASTA"),
    protein_fasta: Optional[Path] = typer.Option(None, help="附加蛋白 FASTA"),
    structure: Optional[Path] = typer.Option(None, help="附加结构文件（PDB/mmCIF）"),
    structure_db: Optional[Path] = typer.Option(None, help="VIA-align 目标结构目录或文件"),
    offline: bool = typer.Option(False, help="离线模式"),
    notes: str = typer.Option("", help="补充说明"),
) -> None:
    """30 秒一键执行微任务对应的干实验 Gate、自动打包 SHA-256 回执并验票。"""
    cfg = load_config()
    cfg.ensure_dirs()
    handle = user or detect_github_user()
    if not handle:
        console.print("[red]无法自动检测 GitHub 用户名，请通过 `--user <handle>` 指定。[/red]")
        raise typer.Exit(2)
    with LabDB(cfg.paths.db) as db:
        try:
            res = auto_run_task(
                cfg=cfg,
                db=db,
                task_id=task_id,
                contributor=handle,
                offline=offline,
                orcid=orcid,
                display_name=display_name,
                affiliation=affiliation,
                hardware_used=hardware_used,
                dna_fasta=dna_fasta,
                protein_fasta=protein_fasta,
                structure=structure,
                structure_db=structure_db,
                notes=notes,
            )
        except Exception as exc:
            console.print(f"[red]执行失败：[/red]{escape(str(exc))}")
            raise typer.Exit(1)
    if res["mode"] == "cloud_exported":
        console.print(f"[yellow]{escape(res['message'])}[/yellow]")
        for cj in res.get("cloud_jobs") or []:
            console.print(f"  - {cj}", markup=False)
        return
    if res["mode"] == "needs_input":
        console.print(f"[yellow]需要补充输入（未生成空回执）：[/yellow]{escape(str(res.get('reason', '')))}")
        for h in res.get("hints") or []:
            console.print(f"  - {h}", markup=False)
        return
    console.print(f"[green]回执已生成[/green]：{escape(res['receipt_path'])} (verdict={res['verdict']}, relation={res['relation']})")
    console.print(f"审计报告：{escape(res['report_md'])}")
    if res["verified_ok"]:
        console.print(f"[bold green]本地验票 PASS[/bold green]；运行 `conjecture-lab net submit --task {escape(task_id)}` 即可发起 PR。")
    else:
        console.print("[bold red]本地验票 FAIL（请补齐缺失指标或产物后重跑 net pack）：[/bold red]")
        for e in res["errors"]:
            console.print(f"  - {e}", markup=False)


@net_app.command("claim")
def net_claim(
    task_id: str = typer.Option(..., "--task", help="微任务 ID"),
    note: str = typer.Option("", help="认领备注"),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅打印 gh 命令，不实际创建 Issue"),
) -> None:
    """发一条轻量 GitHub 软认领 Issue，减少多人撞车重复跑同一 GPU 任务。"""
    cfg = load_config()
    try:
        res = claim_task_issue(cfg.root, task_id, repo_slug=cfg.org.repo_slug, note=note, dry_run=dry_run)
    except Exception as exc:
        console.print(f"[red]认领失败：[/red]{escape(str(exc))}")
        raise typer.Exit(1)
    if res.get("created"):
        console.print(f"[green]软认领 Issue 已创建[/green]：{escape(res['issue_url'])}")
    else:
        console.print(f"[yellow]Dry-run[/yellow]: {escape(res['command'])}")


@net_app.command("pack")
def net_pack(
    task_id: str = typer.Option(..., "--task", help="微任务 ID，如 conj_31__T5_via_decoy"),
    user: Optional[str] = typer.Option(None, "--user", help="GitHub 用户名（留空自动检测）"),
    verdict: str = typer.Option("INCONCLUSIVE", "--verdict", help="SUPPORT | REFUTE | INCONCLUSIVE"),
    kind: Optional[str] = typer.Option(None, "--kind", help="initial | replication | dispute（留空自动推断）"),
    from_report: Optional[Path] = typer.Option(None, "--from-report", help="从 report.json 或 redteam_summary.tsv 自动提取指标"),
    metrics: Optional[str] = typer.Option(None, "--metrics", help="额外 JSON 指标，如 '{\"iptm\":0.76,\"plddt\":85}'"),
    artifact: Optional[list[Path]] = typer.Option(None, "--artifact", help="本地产物文件（自动算 sha256，可重复）"),
    artifact_url: Optional[list[str]] = typer.Option(None, "--artifact-url", help="外部大文件 URL（与 --artifact 一一对应）"),
    orcid: str = typer.Option("", help="你的 ORCID，如 0000-0000-0000-000X"),
    display_name: str = typer.Option("", help="论文署名显示名"),
    affiliation: str = typer.Option("", help="所属单位或 Independent"),
    hardware_used: str = typer.Option("", help="运行硬件描述，如 RTX 4090 / 16-core CPU"),
    notes: str = typer.Option("", help="补充说明（dispute 必填）"),
) -> None:
    """打包本地验证结果与 SHA-256 为标准 Receipt JSON（CC-BY-4.0）。"""
    cfg = load_config()
    handle = user or detect_github_user()
    if not handle:
        console.print("[red]无法自动检测 GitHub 用户名，请通过 `--user <handle>` 指定。[/red]")
        raise typer.Exit(2)
    extra_m = json.loads(metrics) if metrics else None
    out_p, rec = pack_receipt(
        network_dir=cfg.root / "network",
        task_id=task_id,
        contributor=handle,
        verdict=verdict.upper(),  # type: ignore[arg-type]
        kind=kind.lower() if kind else None,  # type: ignore[arg-type]
        metrics=extra_m,
        from_file=from_report.resolve() if from_report else None,
        artifact_paths=[p.resolve() for p in (artifact or [])],
        artifact_urls=artifact_url or [],
        orcid=orcid,
        display_name=display_name,
        affiliation=affiliation,
        hardware_used=hardware_used,
        notes=notes,
    )
    console.print(f"[green]已生成回执[/green]：{escape(str(out_p))}")
    reg = {t.task_id: t for t in load_registry(cfg.root / "network" / "registry.jsonl")}
    priors = [r for _, r in load_all_receipts(cfg.root / "network" / "receipts") if r.task_id == task_id]
    vr = verify_receipt_file(out_p, reg, priors)
    if vr.ok:
        console.print(
            f"[bold green]本地验票 PASS[/bold green] (relation={escape(vr.relation)})；"
            f"可运行 `conjecture-lab net submit --task {escape(task_id)}`。"
        )
    else:
        console.print("[bold red]本地验票 FAIL：[/bold red]")
        for e in vr.errors:
            console.print(f"  - {e}", markup=False)
    for w in vr.warnings:
        console.print(f"  [yellow]WARN:[/yellow] {escape(w)}")


@net_app.command("verify")
def net_verify(
    receipt_path: Optional[Path] = typer.Argument(None, help="单份回执 JSON 路径；留空则全量校验"),
    all_files: bool = typer.Option(False, "--all", help="校验 network/receipts/ 下全部回执"),
    json_out: Optional[Path] = typer.Option(None, "--json-out", help="可选：将验票结果写入 JSON（供 CI 留言）"),
) -> None:
    """运行确定性回执验票与复现冲突检测（CI 与本地通用）。"""
    cfg = load_config()
    net_dir = cfg.root / "network"
    if receipt_path and not all_files:
        reg = {t.task_id: t for t in load_registry(net_dir / "registry.jsonl")}
        priors = load_all_receipts(net_dir / "receipts")
        vr = verify_receipt_file(receipt_path.resolve(), reg, [r for _, r in priors])
        summary = {"total": 1, "passed": int(vr.ok), "failed": int(not vr.ok), "ok": vr.ok, "results": [{"path": str(vr.path), "ok": vr.ok, "task_id": vr.task_id, "contributor": vr.contributor, "relation": vr.relation, "errors": vr.errors, "warnings": vr.warnings}]}
    else:
        summary = verify_all_receipts(net_dir)

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    console.print(
        f"验票完成：total={summary['total']} | passed={summary['passed']} | failed={summary['failed']}",
        markup=False,
    )
    for r in summary["results"]:
        if not r["ok"] or r["warnings"]:
            console.print(f"  - {r['path']} [{ 'PASS' if r['ok'] else 'FAIL' } / {r['relation']}]", markup=False)
            for e in r["errors"]:
                console.print(f"      ERROR: {e}", markup=False)
            for w in r["warnings"]:
                console.print(f"      WARN:  {w}", markup=False)
    if not summary["ok"]:
        raise typer.Exit(1)


@net_app.command("ledger")
def net_ledger(
    dry_run: bool = typer.Option(False, "--dry-run", help="仅预览统计，不写盘"),
) -> None:
    """重算全网积分账本、更新 registry.jsonl、生成 CONTRIBUTORS.md 与 CITATION.cff。"""
    cfg = load_config()
    ledger = rebuild_ledger(
        cfg.root / "network",
        cfg.root,
        write_files=not dry_run,
        repo_slug=cfg.org.repo_slug,
        consortium_name=cfg.org.consortium_name,
    )
    st = ledger["stats"]
    console.print(
        f"[bold green]账本已{'预览' if dry_run else '更新'}[/bold green]："
        f"VERIFIED={st['verified']} / SUBMITTED={st['submitted']} / DISPUTED={st['disputed']} / OPEN={st['open']} "
        f"({st['completion_pct']}%) | 贡献者={st['total_contributors']}（Co-Author+={st['coauthors_count']}）"
    )
    table = Table(title="Top Contributors")
    for col in ("#", "Handle", "Tier", "Points", "Init/Rep/Disp", "ORCID"):
        table.add_column(col)
    for i, c in enumerate(ledger["leaderboard"][:15], 1):
        table.add_row(str(i), f"@{c['handle']}", c["tier"], f"{c['points']:g}", f"{c['initial_count']}/{c['replication_count']}/{c['dispute_won_count']}", c["orcid"] or "-")
    console.print(table)


@net_app.command("submit")
def net_submit(
    task_id: str = typer.Option(..., "--task", help="微任务 ID"),
    user: Optional[str] = typer.Option(None, "--user", help="GitHub 用户名（留空自动检测）"),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅打印 git/gh 命令，不实际推送"),
) -> None:
    """校验通过后自动切分支、提交并通过 `gh` 发起回执 PR。"""
    cfg = load_config()
    handle = user or detect_github_user()
    if not handle:
        console.print("[red]请通过 `--user <handle>` 指定 GitHub 用户名。[/red]")
        raise typer.Exit(2)
    try:
        res = submit_receipt_pr(cfg.root, task_id, handle, dry_run=dry_run)
    except Exception as exc:
        console.print(f"[red]提交中止：[/red]{escape(str(exc))}")
        raise typer.Exit(1)
    if res.get("submitted"):
        console.print(f"[bold green]PR 已创建[/bold green]：{escape(res['pr_url'])}")
    else:
        console.print("[yellow]Dry-run / 未检测到 gh CLI，请手动执行：[/yellow]")
        for cmd in res.get("commands") or []:
            console.print(f"  {cmd}", markup=False)


# ---------- Organization ----------
@org_app.command("status")
def org_status() -> None:
    """查看当前 LBD 组织配置与仓库 slug。"""
    cfg = load_config()
    o = cfg.org
    console.print(f"[bold]{escape(o.display_name)}[/bold] ({escape(o.name)}) — {escape(o.tagline)}")
    console.print(f"Repo Slug: {o.repo_slug}", markup=False)
    console.print(f"Consortium: {o.consortium_name}", markup=False)
    owner, repo = o.repo_slug.split("/", 1) if "/" in o.repo_slug else (o.repo_slug, "conjecture-lab")
    console.print(f"Pages URL: https://{owner.lower()}.github.io/{repo}/", markup=False)


@org_app.command("migrate")
def org_migrate(
    new_org: str = typer.Option(..., "--org", help="目标 GitHub 组织名，如 lbd 或 lbd-research"),
    repo: str = typer.Option("conjecture-lab", "--repo", help="目标仓库名"),
    dry_run: bool = typer.Option(False, "--dry-run", help="仅预览将修改的文件，不写盘"),
) -> None:
    """批量将仓库配置、README、CITATION.cff 与组织主页模板迁移到新 GitHub 组织名。"""
    cfg = load_config()
    try:
        res = migrate_org_slug(cfg.root, new_org=new_org, repo_name=repo, dry_run=dry_run)
    except Exception as exc:
        console.print(f"[red]迁移失败：[/red]{escape(str(exc))}")
        raise typer.Exit(1)
    console.print(
        f"[bold green]组织迁移{'预览' if dry_run else '完成'}[/bold green]："
        f"`{escape(res['old_slug'])}` → `{escape(res['new_slug'])}`（共 {len(res['changed_files'])} 个文件）"
    )
    for item in res["changed_files"]:
        console.print(f"  - {item['file']} ({item['replacements']} 处)", markup=False)
    console.print("\n下一步在 GitHub 上完成仓库转移与主页发布：")
    for cmd in res["commands"]:
        console.print(f"  {cmd}", markup=False)


if __name__ == "__main__":
    app()
