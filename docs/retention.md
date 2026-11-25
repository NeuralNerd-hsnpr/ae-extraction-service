# Data retention and telemetry

Status: draft defaults for this sample service. In a real deployment these
periods come from the sponsor's data management plan and must be approved.

| Data | Where | Retention | Access |
|---|---|---|---|
| Clinical note text (request) | Not stored. Only its SHA-256 hash (`request_hash`) | n/a | n/a |
| Extracted events | `adverse_events` | Life of the study + archive period | Study team (role-based) |
| Audit records | `audit_events` (append-only, enforced by trigger) | Same as the study records; never deleted early | Read-only for QA/audit |
| Model call logs (tokens, model, prompt version) | Application logs | 90 days | Engineering on-call |
| Prompts / model outputs in traces | Not emitted by default | If enabled: 30 days, redacted | Restricted group |
| Evaluation datasets | `evals/reference/` | Versioned in git | CODEOWNERS review for changes |

Rules:
- Note text and patient data are never written to logs or traces.
  `extract_events` logs only IDs, token counts, model and prompt version.
- Fixtures and evaluation cases are synthetic. No real patient data in git.
- Audit rows cannot be updated, deleted or truncated (`migrations/0001_initial.sql`,
  tested in `tests/integration/test_extractions.py::test_audit_trail_cannot_be_changed`).
