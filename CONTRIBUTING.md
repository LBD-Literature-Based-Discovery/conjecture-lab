# Contributing to Conjecture Lab

Welcome! **Conjecture Lab** coordinates reproducible dry-lab auditing, artifact red-teaming, and open scientific discovery across Anthropic's 270 *Claude Conjectures* via a **GitHub-native, zero-server network of 1,620 micro-tasks** (`Apache-2.0` code · `CC-BY-4.0` receipts & benchmark data).

Every merged PR — whether a 5-minute CPU check, a replication, a bug fix, or a 24 GB GPU fold — earns permanent credit in [CONTRIBUTORS.md](CONTRIBUTORS.md), [CITATION.cff](CITATION.cff), and the [Live Observatory](https://lbd-literature-based-discovery.github.io/conjecture-lab/).

---

## 3-Rung Contributor Ladder (Pick Your Comfort Level)

| Rung | Time & Hardware | Best Starting Tasks | Reward |
| :---: | :--- | :--- | :--- |
| **1. First PR (Beginner)** | **5–10 min · Browser / CPU** | `T1_lit_audit` (literature/alias check) or `T5_via_decoy` (reverse-backbone control) | `1.0×` initial · `0.8×` replication · auto-invite to LBD org |
| **2. Core Analyst** | **10–20 min · CPU / 8 GB GPU** | Data-ready `T3_dnds_phylo` (`PRJNA >= 2`), `T2_sra_contam`, or engineering/profile PRs | `12–15 pts` · fast path to **Tier 2 Co-Author** (`≥ 50 pts` or 1 full conjecture) |
| **3. Heavy Compute / Lead** | **30+ min · 24 GB+ Cloud GPU or Review** | `T4_boltz2_fold`, `T6_ala_md` (via `scripts/run_boltz2_cloud.sh`), or lead a `META-*` track | `18–25 pts` · **Tier 3 Track Lead** (leading author on track preprint) |

> **Accepted falsifications earn `2.0×` points.** Finding an artifact, contamination, or false positive is more valuable than confirming a hypothesis.

---

## 4 Ways to Contribute (Pick One)

### A. Zero-Install in Your Browser (Fastest)
- **GitHub Codespaces**: Click **Open in Codespaces** from [README.md](README.md) — Python 3.12, `uv`, and `conjecture-lab` are pre-installed.
- **Google Colab**: Open `notebooks/conjecture_lab_quickstart.ipynb` directly in Colab to explore targets and run FFT/NCD demos with zero local setup.

### B. Let Your AI Coding Agent Help (MCP / Skill)
Conjecture Lab ships a zero-dependency stdio MCP server (`conjecture-lab mcp`) and an Agent Skill (`skills/conjecture-lab/SKILL.md`) for Claude Code, Cursor, Antigravity, Codex, and OpenClaw.

```json
{
  "mcpServers": {
    "conjecture-lab": {
      "command": "conjecture-lab",
      "args": ["mcp"]
    }
  }
}
```

### C. Local 30-Second CLI Flow
```bash
git clone https://github.com/LBD-Literature-Based-Discovery/conjecture-lab.git
cd conjecture-lab
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Optional on Linux (no root): compile anthropics/via-align + mkdssp >= 4.3
bash scripts/setup_tools.sh
export PATH="$PWD/.local/bin:$PATH"

conjecture-lab quickstart
conjecture-lab net status
```

### D. Complete & Submit a Micro-Task Receipt PR
```bash
conjecture-lab catalog sync
conjecture-lab net next --gpu cpu --track META-06 --ready-only
conjecture-lab net run --task <task_id> --orcid 0000-0000-0000-000X
conjecture-lab net verify --all
conjecture-lab net submit --task <task_id> --dry-run   # drop --dry-run to open PR
```

---

## Receipt & PR Integrity Rules (Enforced by CI)

**T3 evidence scope:** catalog accessions (including BioProject and BioSample identifiers) are candidate data sources only. Metadata-only G3 is neutral and does not establish homolog replication or a verified dN/dS result; substantiate a scientific receipt with actual evidence. See [the methodological note](docs/G3_EVIDENCE_SCOPE.md).
1. **Strict author match**: Your receipt file must live at `network/receipts/<task_id>/<your_github_handle>.json`. CI rejects PRs where `<filename>` does not match the PR author.
2. **No empty `SKIP` submissions**: Only submit substantive, data-backed outputs. `T2`/`T3`/`T5` gates that report `SKIP` will not pack empty scoring receipts.
3. **No big binaries in Git**: Host `.cif`, `.pdb`, `.tsv`, `.fastq`, and trajectories externally (Zenodo, Hugging Face Dataset, GitHub Release) and commit only the `< 20 KB` receipt JSON with its 64-hex `SHA-256` digest and URL.
4. **No self-dispute approval**: Never set `dispute_accepted: true` in a receipt; accepted disputes are recorded exclusively by stewards in `network/accepted_disputes.json` (protected by `.github/CODEOWNERS`).
5. **No secrets**: Never commit `.env`, API keys, or local `data/runs/` artifacts.

---

## Engineering & Scientific PRs Also Welcome
1. **Discovery Profiles (`configs/profiles/*.yaml`)**: New CPU prescreen profiles for archaea, plant microproteins, Materials Project CIF/JSONL, TESS/ZTF light curves, or GNPS mass spectra.
2. **Calibration Benchmarks (`data/samples/calibration_set.json`)**: Verified positive (confirmed) and negative (retracted/artifact) cases to sharpen the 5-seat Tribunal.
3. **Bayesian Assay Catalog (`src/conjecture_lab/audit/bayesian.py`)**: Better sensitivity (`tpr`), false-positive rate (`fpr`), cost, and turnaround estimates.
4. **Structural Red-Team Controls (`src/conjecture_lab/tools/struct_redteam.py`)**: Helix-fraction stratification, SS-preserving shuffles, or Foldseek decoy parity.
5. **Observatory & Tooling**: UI accessibility, tests, docs, or MCP tool enhancements.

Run the offline test suite before opening a code PR:
```bash
.venv/bin/pytest -v
.venv/bin/conjecture-lab net verify --all
```

---

## Governance & Attribution
Full scoring multipliers, anti-farming rules, 4-tier authorship ladder (`Contributor` → `Co-Author` → `Track Lead` → `Steward`), `Apache-2.0` / `CC-BY-4.0` licensing, and grant/IP boundaries are documented in [CHARTER.md](CHARTER.md). See also [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).
