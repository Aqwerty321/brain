-- Working-state snapshots for continuity across compaction / resume / new sessions.
CREATE TABLE IF NOT EXISTS brain.session_state (
  id          bigserial PRIMARY KEY,
  ts          timestamptz NOT NULL DEFAULT now(),
  session_id  text,
  repo        text,
  cwd         text,
  trigger     text,               -- precompact:auto | precompact:manual | stop | session-end
  state       jsonb NOT NULL,     -- {goal, prompts[], plan[], files_edited[], files_read[], failing[], last_assistant}
  text        text NOT NULL       -- rendered, injectable form
);
CREATE INDEX IF NOT EXISTS session_state_repo ON brain.session_state (repo, ts DESC);
CREATE INDEX IF NOT EXISTS session_state_session ON brain.session_state (session_id, ts DESC);
