-- 0001: initial schema. Never edit this file; add a new numbered migration.

CREATE TABLE subjects (
    study_id   text NOT NULL,
    subject_id text NOT NULL,
    PRIMARY KEY (study_id, subject_id)
);

CREATE TABLE extractions (
    id               bigserial PRIMARY KEY,
    idempotency_key  text        NOT NULL UNIQUE,
    request_hash     text        NOT NULL,
    study_id         text        NOT NULL,
    status           text        NOT NULL
        CHECK (status IN ('processing', 'accepted', 'needs_review', 'failed')),
    subject_id       text,
    model            text,
    prompt_version   text,
    llm_attempts     integer     NOT NULL DEFAULT 0,
    input_tokens     integer     NOT NULL DEFAULT 0,
    output_tokens    integer     NOT NULL DEFAULT 0,
    issues           jsonb       NOT NULL DEFAULT '[]'::jsonb,
    error            text,
    claim_token      uuid,       -- set when a worker claims the row; required to complete it
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE adverse_events (
    id             bigserial PRIMARY KEY,
    extraction_id  bigint  NOT NULL REFERENCES extractions (id),
    event_index    integer NOT NULL,
    verbatim_term  text    NOT NULL,
    start_date     date    NOT NULL,
    end_date       date,
    severity       text    NOT NULL CHECK (severity IN ('MILD', 'MODERATE', 'SEVERE')),
    serious        boolean NOT NULL,
    outcome        text,
    UNIQUE (extraction_id, event_index)
);

-- Audit trail: rows can be added, never changed or deleted.
CREATE TABLE audit_events (
    id             bigserial PRIMARY KEY,
    extraction_id  bigint      NOT NULL REFERENCES extractions (id),
    event_type     text        NOT NULL,
    actor          text        NOT NULL,
    details        jsonb       NOT NULL DEFAULT '{}'::jsonb,
    created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE FUNCTION audit_events_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'audit_events is append-only';
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER audit_events_no_update_delete
    BEFORE UPDATE OR DELETE ON audit_events
    FOR EACH ROW EXECUTE FUNCTION audit_events_append_only();

CREATE TRIGGER audit_events_no_truncate
    BEFORE TRUNCATE ON audit_events
    FOR EACH STATEMENT EXECUTE FUNCTION audit_events_append_only();
