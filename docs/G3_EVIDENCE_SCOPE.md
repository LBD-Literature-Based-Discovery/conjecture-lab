# Methodological note: candidate accessions versus replication evidence

## Reproducible issue

At upstream commit `1aba83b81ceffc44a480f3d380502bde4041318c`, the catalog
extractor placed identifiers starting with either `PRJ` or `SAM` directly
into `AuditInput.homolog_projects`. G3 awarded support for their distinct
count, and the Bayesian update treated the count as independent replication.
BioSample identifiers are not BioProjects; even distinct BioProject
accessions mentioned by a hypothesis do not demonstrate that homologous
sequences were recovered independently.

A synthetic input containing one project (`PRJNA100`) and three BioSamples
(`SAMN101`, `SAMN102`, `SAMN103`), without any sequence or alignment,
previously returned four “independent projects”, `PASS`, score 80, and a
likelihood ratio of 1.8. A metadata-only result cannot justify that update.

A read-only inventory of that commit found 14 committed T3 receipts; all
14 were labelled SUPPORT and had neither a recorded dN/dS value nor an
artifact, with notes identifying the automatic G3 run. This is an evidence
provenance limitation, **not** a finding that the biological hypotheses
are false, nor a judgment on contributors' scientific work. No receipt
was retracted, rewritten, or declared disputed.

## Proposed behavior

- Classify catalog BioProject and BioSample mentions separately. A candidate
  count is useful for locating data, not for demonstrating reproduction.
- Populate dedicated candidate fields instead of the explicitly provided
  homolog-project input. Metadata-only G3 is SKIP (neutral LR=1), retains
  its candidate inventory, and is not packed automatically as a scored
  receipt. The existing `--ready-only` search is a triage hint, not
  an assurance of sequence availability.
- Carry scope and candidate counts into extracted receipt metrics. Reject
  a new receipt explicitly marked metadata-only if it claims biological
  SUPPORT/REFUTE or a sequence-derived metric; metadata-only INCONCLUSIVE
  remains unscored. Warn on legacy count-only SUPPORT receipts that have
  no recorded dN/dS, artifact, or parameters, without changing their archived
  files or eligibility/ledger policy.
- Distinguish candidate BioProjects from BioSamples in newly generated
  opportunity reports and MCP accession fields. Existing cached summary
  counts should be regenerated from their source details; do not silently
  rewrite historical receipts.

## Limits

This is a scope/attribution fix, not a validation of any specific conjecture,
a new sequence search, proof of independently sampled laboratories, or a
validated Bayesian calibration. Explicit homolog project inputs remain
user-supplied claims; they require provenance and review. No new scientific
result is asserted. Methodology and validation only.

## Verification

`PYTHONPATH=src pytest -q tests/test_g3_evidence_scope.py`

The regression suite covers mixed accession classes, all-candidate inputs
even with several distinct projects, explicit homolog input compatibility,
neutral Bayesian updating, opportunity counts, actual runner behavior, and
receipt extraction/verification.
