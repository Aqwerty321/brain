-- Heavy jobs (bootstrap, repo refresh, nightly) hold one lease: a Postgres advisory lock on the holder's own
-- connection, released if the holder dies. This table is its visible record; the gateway's start-up reconciler
-- marks runs a restart or crash cut short, and finishes the repo refreshes they were doing.
CREATE TABLE IF NOT EXISTS brain.jobs (
  id          bigserial PRIMARY KEY,
  job         text NOT NULL,            -- nightly | bootstrap:<slug> | refresh:<slug>
  who         text,                     -- gateway | cli | nightly | reconciler
  pid         int,
  started_at  timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz,
  outcome     text                      -- ok | failed: ... | interrupted
);
CREATE INDEX IF NOT EXISTS jobs_open ON brain.jobs (id) WHERE finished_at IS NULL;

-- Guardrail anti-nag. What PreToolUse(Edit) showed in a session: once per memory and file, and a memory shown for
-- three files goes quiet for the session. Cleared on compaction, when the earlier notes leave the context.
CREATE TABLE IF NOT EXISTS brain.guardrail_hits (
  session_id  text NOT NULL,
  document_id text NOT NULL,
  path        text NOT NULL,
  ts          timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (session_id, document_id, path)
);
-- Confidence signal per memory: sessions in which it went quiet (it matched file after file by name, so it is
-- likely not about those edits). Ranked lower for edits; `brain review` lists the noisiest to narrow or reject.
CREATE TABLE IF NOT EXISTS brain.guardrail_stats (
  document_id    text PRIMARY KEY,
  shown          int NOT NULL DEFAULT 0,
  quiet_sessions int NOT NULL DEFAULT 0,
  last_shown     timestamptz
);
