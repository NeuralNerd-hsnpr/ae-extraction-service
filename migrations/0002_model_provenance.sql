-- 0002: record full model provenance per extraction (CLAUDE.md section 6).
-- `model` (from 0001) keeps the model id the API returned.
-- New columns are nullable: rows written before this migration stay unchanged.

-- Adding nullable columns without a default is metadata-only (no rewrite), but
-- it still needs an ACCESS EXCLUSIVE lock: fail fast instead of queueing behind
-- long transactions and blocking traffic. The migration runner wraps each file
-- in a transaction, so SET LOCAL applies to this file only.
SET LOCAL lock_timeout = '5s';

ALTER TABLE extractions
    ADD COLUMN provider              text,
    ADD COLUMN model_requested       text,
    ADD COLUMN sdk_version           text,
    ADD COLUMN output_schema_version text;
