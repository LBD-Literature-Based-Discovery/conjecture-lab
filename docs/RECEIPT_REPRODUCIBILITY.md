# Receipt reproducibility and evidence-status audit

The network verifier checks receipt schema, task requirements and scoring metadata. It does not verify the underlying scientific evidence or guarantee that every result can be rerun from committed files.

Use the read-only metadata inventory before creating a release or undertaking independent replication:

```sh
python scripts/audit_receipt_provenance.py > receipt-provenance.json
conjecture-lab net verify --all
```

The JSON inventory counts recorded parameters, tool versions, artifacts and artifact URLs and binds the ledger inputs to a sorted SHA-256 manifest. It performs no remote fetch, does not verify artifact bytes, and leaves every receipt and score unchanged. The digest is an input-snapshot identifier, not a signature. It is distinct from the actual generated ledger, whose timestamp can change.

For a contributor preparing replication, parameter settings and artifact links are useful discovery cues. An absent field may be allowed for a given task type; the inventory is descriptive, not an additional acceptance gate. In particular, a receipt can be schema-valid without constituting independent replication.

## Initial audit (commit c9998995c6e925a19fd792e0c38d743ef1fac3e8)

| Metadata recorded | Count |
|---|---:|
| Receipts | 15 |
| Nonempty tool versions | 15 |
| Nonempty parameters | 1 |
| Artifact entries | 0 |
| Artifact URLs | 0 |

Input manifest SHA-256: `2c350be3ea7925491c511d1766c2b37f643850b78fce00adef3516ae8cf4d129`.

The absence of artifact links is permitted for the two task types in this snapshot; it is not evidence of fabrication or invalid results. Explicit parameter/identifier provenance would nevertheless help independent replicators reproduce results. No scientific conclusions are evaluated here, and no historical data or scores are changed.

## Evidence-state consistency

The charter distinguishes valid initial receipts, independent replications and pending versus accepted disputes. Existing SKIP entries remain visible (including the original task-status history) but cannot anchor a replication; pending disputes cannot act as initial reference receipts either. Informative evidence following an empty receipt receives the initial-receipt treatment. A pending/conflicting dispute or an empty SKIP does not establish completion of a micro-task for the six-task authorship criterion. Accepted disputes retain their existing steward-controlled treatment.

These changes are covered by isolated synthetic regression fixtures. The historical 15-receipt ledger is identical before and after the correction, ignoring the regenerated timestamp.
