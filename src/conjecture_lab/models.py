"""Core Pydantic models shared across Direction 2 (audit) and Direction 1 (discovery)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class GateStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"
    PENDING_CLOUD = "PENDING_CLOUD"


class AuditVerdict(str, Enum):
    STRONG_SUPPORT = "STRONG_SUPPORT"
    UNCERTAIN = "UNCERTAIN"
    LIKELY_ARTIFACT = "LIKELY_ARTIFACT"


class LeadStatus(str, Enum):
    RAW = "RAW"
    ENRICHED = "ENRICHED"
    CRITIC_PASSED = "CRITIC_PASSED"
    REJECTED = "REJECTED"
    VERIFIED = "VERIFIED"


class ConjectureRecord(BaseModel):
    id: str
    title: str
    section: str = ""
    collection: str = "1"
    status: str = "conjecture"
    current_version: int = 1
    first_released_at: str | None = None
    topics: list[str] = Field(default_factory=list)
    short_title: str = ""
    summary: str = ""
    url: str = ""
    raw_json: dict[str, Any] = Field(default_factory=dict)


class AuditInput(BaseModel):
    """Normalized input for Direction 2's 6-gate audit pipeline."""

    target_id: str
    title: str
    claim: str
    section: str = ""
    keywords: list[str] = Field(default_factory=list)
    dna_fasta_path: str | None = None
    protein_fasta_path: str | None = None
    structure_path: str | None = None
    structure_db_path: str | None = None
    rna_sequence: str | None = None
    dna_sequence: str | None = None
    protein_sequence: str | None = None
    ligand_smiles: list[str] = Field(default_factory=list)
    accessions: list[str] = Field(default_factory=list)
    # Explicitly supplied homolog project evidence, not catalog mentions.
    homolog_projects: list[str] = Field(default_factory=list)
    candidate_bioprojects: list[str] = Field(default_factory=list)
    candidate_biosamples: list[str] = Field(default_factory=list)
    codon_pair: tuple[str, str] | None = None
    external_structure_metrics: dict[str, float] = Field(default_factory=dict)
    outcome_note: str = ""
    related_ids: list[str] = Field(default_factory=list)
    source_url: str = ""


class GateResult(BaseModel):
    gate: int
    name: str
    status: GateStatus
    score: float = Field(ge=0.0, le=100.0)
    summary: str
    metrics: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class FalsificationStep(BaseModel):
    action_id: str
    name: str
    stage: Literal["dry_lab", "cloud_gpu", "wet_lab"]
    cost_usd: float
    time_hours: float
    eig_bits: float
    bits_per_dollar: float
    lr_positive: float
    lr_negative: float
    posterior_if_pos: float
    posterior_if_neg: float
    rationale: str = ""


class BayesianSummary(BaseModel):
    prior: float
    posterior: float
    prior_reason: str
    total_log10_bf: float
    entropy_bits: float
    waterfall: list[dict[str, Any]] = Field(default_factory=list)
    falsification_plan: list[FalsificationStep] = Field(default_factory=list)


class AuditReport(BaseModel):
    run_id: str
    target_id: str
    title: str
    claim: str
    created_at: str = Field(default_factory=utc_now)
    offline: bool = False
    llm_mode: str = "heuristic"
    verdict: AuditVerdict
    overall_score: float = Field(ge=0.0, le=100.0)
    gates: list[GateResult]
    bayesian: BayesianSummary | None = None
    signal_profile: dict[str, Any] = Field(default_factory=dict)
    redteam: dict[str, Any] = Field(default_factory=dict)
    outcome_note: str = ""
    synthesis: str = ""
    recommended_wet_experiment: str = ""
    cloud_jobs: list[str] = Field(default_factory=list)
    report_dir: str = ""


class AnomalyCandidate(BaseModel):
    candidate_id: str
    source: str
    mode: Literal["fasta_window", "via_align_tsv", "tabular_jsonl", "lightcurve_jsonl"]
    score: float
    coords: str = ""
    features: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)


class CriticVerdict(BaseModel):
    score: int = Field(ge=0, le=100)
    passed: bool
    veto_triggered: bool = False
    veto_reasons: list[str] = Field(default_factory=list)
    advocate_brief: str = ""
    skeptic_brief: str = ""
    artifact_hunter_brief: str = ""
    evolutionist_brief: str = ""
    analogy_hunter_brief: str = ""
    engineering_spin_offs: list[str] = Field(default_factory=list)
    seat_scores: dict[str, int] = Field(default_factory=dict)
    mandatory_checks: dict[str, str] = Field(default_factory=dict)


class LeadRecord(BaseModel):
    lead_id: str
    run_id: str
    profile: str
    candidate_id: str
    status: LeadStatus = LeadStatus.RAW
    title: str
    hypothesis: str
    anomaly_type: str = "unknown"
    coords: str = ""
    initial_score: float = 0.0
    final_score: float = 0.0
    evidence_card: dict[str, Any] = Field(default_factory=dict)
    critic: CriticVerdict | None = None
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)
