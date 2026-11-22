-- Small key/value store for worker watermarks and runtime flags.
CREATE TABLE IF NOT EXISTS brain.kv (k text PRIMARY KEY, v jsonb NOT NULL, updated_at timestamptz NOT NULL DEFAULT now());
