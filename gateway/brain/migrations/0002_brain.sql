-- Gateway-owned shared state, schema `brain`: event outbox, proposals, activations, usage log.

CREATE TABLE IF NOT EXISTS brain.events (
  id         bigserial PRIMARY KEY,
  ts         timestamptz NOT NULL DEFAULT now(),
  kind       text NOT NULL,
  scope      text,
  session_id text,
  payload    jsonb NOT NULL DEFAULT '{}'::jsonb,
  status     text NOT NULL DEFAULT 'pending',   -- pending | done | failed
  attempts   int NOT NULL DEFAULT 0,
  error      text
);
CREATE INDEX IF NOT EXISTS events_pending ON brain.events (id) WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS brain.proposals (      -- judgments for Claude (supersession, promotion, ...)
  id          bigserial PRIMARY KEY,
  ts          timestamptz NOT NULL DEFAULT now(),
  kind        text NOT NULL,
  scope       text,
  priority    int NOT NULL DEFAULT 1,             -- 1 low .. 3 high (may wake a session)
  summary     text NOT NULL,
  evidence    jsonb NOT NULL DEFAULT '{}'::jsonb,
  suggested   jsonb NOT NULL DEFAULT '{}'::jsonb,
  status      text NOT NULL DEFAULT 'open',       -- open | accepted | rejected | expired
  resolved_at timestamptz,
  resolved_by text
);
CREATE INDEX IF NOT EXISTS proposals_open ON brain.proposals (scope, priority DESC) WHERE status = 'open';

CREATE TABLE IF NOT EXISTS brain.activations (    -- what each retrieval served (Hebbian input, eval replay)
  id          bigserial PRIMARY KEY,
  ts          timestamptz NOT NULL DEFAULT now(),
  session_id  text,
  tool        text NOT NULL,
  repo        text,
  query       text,
  items       jsonb NOT NULL,                     -- [{id, layer, score, path, start, end, evidence_id}]
  latency_ms  real
);
CREATE INDEX IF NOT EXISTS activations_session ON brain.activations (session_id, ts);

CREATE TABLE IF NOT EXISTS brain.evidence_use (   -- spans Claude actually opened/edited after a retrieval
  id            bigserial PRIMARY KEY,
  ts            timestamptz NOT NULL DEFAULT now(),
  session_id    text,
  activation_id bigint REFERENCES brain.activations(id) ON DELETE SET NULL,
  item_id       text,
  action        text NOT NULL,                    -- read | edit | write
  path          text,
  start_line    int,
  end_line      int
);
