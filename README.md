# ae-extraction-service

A small Python 3.12 service that extracts **adverse events** from clinical
notes with Claude, then decides with deterministic code whether the result can
be trusted. It's a sample of how I build LLM systems for regulated
environments: **the model suggests, the code decides, and everything is tested
and traceable.**

All clinical text in this repo is synthetic.

## How it works

```
POST /v1/extractions  (Idempotency-Key, X-Actor)
  │
  ├─ 1. claim       Postgres: insert-or-reclaim the key (claim token + lease)
  ├─ 2. extract     Claude via tool use → Pydantic schema
  │                 invalid output → repaired with the exact error (max 2 retries)
  ├─ 3. validate    deterministic gate: CDISC terms, dates, enrolment,
  │                 term-in-source, duplicates   (src/ae_service/core)
  └─ 4. store       one transaction: events + status + audit record
                    status = accepted | needs_review
```

| Concern | How it's handled | Where it's tested |
|---|---|---|
| LLM output is untrusted | Forced tool call, Pydantic schema, repair loop, deterministic gate | `tests/unit/test_extractor.py`, `test_validation.py` |
| Prompt injection | Note wrapped as data, closing tag escaped, gate enforced in code | `test_note_cannot_close_the_data_block`, `test_model_that_follows_injected_instructions_is_caught` |
| Retries and duplicates | Idempotency key + request hash; same key + different body → 409 | `test_same_key_*`, `test_concurrent_requests_with_same_key_call_model_once` |
| Crashed or slow workers | Lease + claim token, both checked in the statement that commits: a worker whose lease has expired cannot write, whether or not another worker has reclaimed the row yet. A worker never starts a model attempt its lease cannot cover (timeout x SDK retries, checked at startup and before each attempt), and every refused write is recorded in the audit trail | `test_crashed_worker_*`, `test_old_worker_cannot_write_after_losing_its_lease`, `test_expired_worker_cannot_commit_even_before_anyone_reclaims`, `test_repair_attempt_is_skipped_when_the_lease_cannot_cover_it`, `test_lease_must_outlast_one_worst_case_model_attempt` |
| Partial writes | One transaction per result | `test_db_error_while_saving_rolls_back_everything` |
| Audit trail | Append-only, enforced by a DB trigger | `test_audit_trail_cannot_be_changed` |
| Quality regressions | Eval harness, per-metric thresholds, stored baseline | `evals/`, `tests/unit/test_eval_scoring.py` |
| Weak tests | Mutation testing on the validation gate (125/125 killed) | `mutmut run` in CI |

## Run it

```bash
uv sync
docker compose up -d                       # Postgres for integration tests
export AE_TEST_ADMIN_URL=postgresql://postgres:postgres@localhost:5432/postgres

uv run pytest -q -m "" --cov=src           # all tests (no real model calls)
uv run mutmut run && uv run mutmut results # mutation testing on src/ae_service/core
uv run python -m evals.run --suite reference
```

Run the API (needs a real key):

```bash
uv run python -m ae_service.migrate "$AE_DATABASE_URL"
AE_DATABASE_URL=... AE_ANTHROPIC_API_KEY=... \
  uv run uvicorn ae_service.api:create_app --factory
```

`AE_ANTHROPIC_BASE_URL` can point at another Claude endpoint, such as Microsoft Foundry.

## Evaluation

`evals/reference/cases.jsonl` holds 10 synthetic cases, each with a recorded
model answer and the expected result. The default run **replays** those answers,
so it's deterministic and runs in CI without an API key. `--live --repeats N`
calls the real model and reports the mean and standard deviation.

Current baseline (`evals/baseline.json`):

| metric | value | rule |
|---|---|---|
| false_accept_rate | 0.000 | max 0.0, critical |
| review_recall | 1.000 | min 1.0, critical |
| event_recall | 0.700 | min 0.70 |
| field_accuracy | 0.929 | min 0.90 |
| accept_rate_on_good | 1.000 | min 0.90 |

## Known limits (found by the tests, not hidden)

- **"The term appears in the note" isn't proof that it's true.** Injected text
  can satisfy it. In the injection test, only the enrolment check caught the
  attack. A real system needs more independent checks (for example a separate
  checker model, or comparing against EDC data).
- **The gate can't detect a wrong severity.** Case `c04` (model said
  MODERATE, the note says mild) is accepted. Only `field_accuracy` in the
  evaluation shows this error.
- **Evaluation answers are hand-written, not recorded from a live model.** They
  test the pipeline and the scoring. Live runs (`--live`) are needed to
  measure the model itself.

## Working with coding agents

[`CLAUDE.md`](CLAUDE.md) holds the rules coding agents follow in this repo:
test first, real check output, self-review plus independent review, and a
"what I did NOT verify" section in every report. CI enforces the same checks
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).
