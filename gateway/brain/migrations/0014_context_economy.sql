-- Context economy (2026-12-13). One stratakinesis session ran 196 subagents through workflows: 13,485 tool calls that
-- returned 113M characters, 3,341 same-agent re-reads, session.py read by 79 agents, brain called about a dozen
-- times. These tables let the hooks see that while it happens: what each conversation context (main thread or one
-- subagent) read, and how much tool output each one pulled in.
CREATE TABLE IF NOT EXISTS brain.read_log (
  id         bigserial PRIMARY KEY,
  ts         timestamptz NOT NULL DEFAULT now(),
  session_id text NOT NULL,
  agent_id   text NOT NULL DEFAULT '',        -- '' = main thread
  path       text NOT NULL,                   -- absolute
  start_line int,                             -- NULL: from the top
  end_line   int,                             -- NULL: to the end
  mtime      double precision,                -- the file's mtime when it was read: a changed file is a fair re-read
  chars      int NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS read_log_session_path ON brain.read_log (session_id, path);
CREATE INDEX IF NOT EXISTS read_log_ts ON brain.read_log (ts);

CREATE TABLE IF NOT EXISTS brain.agent_volume (
  session_id   text NOT NULL,
  agent_id     text NOT NULL DEFAULT '',
  agent_type   text,
  started      timestamptz NOT NULL DEFAULT now(),
  calls        int NOT NULL DEFAULT 0,
  result_chars bigint NOT NULL DEFAULT 0,     -- characters of tool output that entered this context
  searches     int NOT NULL DEFAULT 0,        -- grep -r / rg / find / git grep over the repo
  brain_calls  int NOT NULL DEFAULT 0,
  rereads      int NOT NULL DEFAULT 0,
  updated      timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (session_id, agent_id)
);
