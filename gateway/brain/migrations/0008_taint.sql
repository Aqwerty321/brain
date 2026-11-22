-- Memory-poisoning defence by provenance: sessions that read untrusted content are tainted; their memory
-- writes are quarantined (kept for review; never recalled, injected or auto-promoted until approved).
CREATE TABLE IF NOT EXISTS brain.session_taint (
  id         bigserial PRIMARY KEY,
  ts         timestamptz NOT NULL DEFAULT now(),
  session_id text NOT NULL,
  source     text NOT NULL,       -- tool name / command class
  detail     text
);
CREATE INDEX IF NOT EXISTS session_taint_sid ON brain.session_taint (session_id);
-- PreToolUse(retain) binds the content hash to the real Claude session id; the MCP call is matched by hash.
CREATE TABLE IF NOT EXISTS brain.pending_retains (
  content_sha text PRIMARY KEY,
  session_id  text NOT NULL,
  ts          timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE brain.memory_docs ADD COLUMN IF NOT EXISTS taint text[] NOT NULL DEFAULT '{}';
ALTER TABLE brain.memory_docs ADD COLUMN IF NOT EXISTS flags text[] NOT NULL DEFAULT '{}';
