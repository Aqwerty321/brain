-- Session evidence bundle: code bodies code_context already showed in one conversation context (the main thread, or
-- one subagent), so a repeat within minutes sends a reference instead of the same lines. Reset on compaction and on
-- session start; only recent serves count, since Claude Code may also clear old tool results mid-session.
CREATE TABLE IF NOT EXISTS brain.call_bindings (
  sha        text PRIMARY KEY,               -- sha256 of the code_context query (its PreToolUse hook sees it first)
  session_id text NOT NULL,
  agent_id   text NOT NULL DEFAULT '',       -- '' = main thread
  ts         timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS brain.served_evidence (
  session_id  text NOT NULL,
  agent_id    text NOT NULL DEFAULT '',
  evidence_id text NOT NULL,                 -- content-addressed: a changed body gets a new id
  lines       int NOT NULL,                  -- body lines shown
  ts          timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (session_id, agent_id, evidence_id)
);
