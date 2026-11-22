-- Write governance for memories retained through the gateway (Hindsight holds the content; this holds
-- status). One Hindsight document per retain => reject = true delete (DELETE /documents/{id}).
CREATE TABLE IF NOT EXISTS brain.memory_docs (
  document_id  text PRIMARY KEY,
  bank         text NOT NULL,
  repo         text,
  kind         text NOT NULL,          -- fact | decision | preference | observation | constraint | state
  source       text NOT NULL,          -- claude-code | user | import | hook:<event>
  status       text NOT NULL DEFAULT 'provisional',   -- provisional | approved | rejected
  content      text NOT NULL,
  redactions   text[] NOT NULL DEFAULT '{}',
  session_id   text,
  created_at   timestamptz NOT NULL DEFAULT now(),
  decided_at   timestamptz,
  decided_by   text
);
CREATE INDEX IF NOT EXISTS memory_docs_status ON brain.memory_docs (status, created_at);
CREATE INDEX IF NOT EXISTS memory_docs_bank ON brain.memory_docs (bank, kind);
