-- Code layer (GraphKV structure + MDEMG associative memory), schema `code`, owner brain_gateway.
-- Identity of a symbol = SCIP stable key (version-normalised). Rows vanish by valid_to, not DELETE,
-- for files/symbols, so "what changed" is queryable; structural edges are rebuilt per reindex;
-- learned edges (coactivated/semantic/applies_to/failed_with) survive reindexes.

CREATE TABLE IF NOT EXISTS code.repos (
  slug        text PRIMARY KEY,
  root        text NOT NULL,
  head_commit text,
  branch      text,
  indexed_at  timestamptz,
  indexers    jsonb NOT NULL DEFAULT '{}'::jsonb,   -- {"scip-python": "0.6.8", ...}
  settings    jsonb NOT NULL DEFAULT '{}'::jsonb,   -- include/exclude globs, test command, ...
  created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS code.files (
  id             bigserial PRIMARY KEY,
  repo           text NOT NULL REFERENCES code.repos(slug) ON DELETE CASCADE,
  path           text NOT NULL,
  lang           text,
  content_sha256 text NOT NULL,
  bytes          int,
  line_count     int,
  git_last_ts    timestamptz,
  git_touches    int,
  valid_from     timestamptz NOT NULL DEFAULT now(),
  valid_to       timestamptz
);
CREATE UNIQUE INDEX IF NOT EXISTS files_current ON code.files (repo, path) WHERE valid_to IS NULL;

CREATE TABLE IF NOT EXISTS code.symbols (
  id           bigserial PRIMARY KEY,
  repo         text NOT NULL REFERENCES code.repos(slug) ON DELETE CASCADE,
  file_id      bigint NOT NULL REFERENCES code.files(id) ON DELETE CASCADE,
  key          text NOT NULL,          -- stable SCIP key
  name         text NOT NULL,
  qualname     text NOT NULL,          -- Class.method within its module
  module       text,                   -- dotted module / path stem
  kind         text NOT NULL,          -- function | method | class | variable | module
  path         text NOT NULL,
  start_line   int NOT NULL,
  end_line     int NOT NULL,
  name_line    int NOT NULL,
  signature    text,
  doc          text,
  parent_key   text,
  body_sha256  text,                   -- sha256 of lines start..end at index time
  precision    text NOT NULL DEFAULT 'scip',   -- scip | heuristic
  valid_from   timestamptz NOT NULL DEFAULT now(),
  valid_to     timestamptz
);
CREATE UNIQUE INDEX IF NOT EXISTS symbols_current ON code.symbols (repo, key) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS symbols_name ON code.symbols (repo, lower(name)) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS symbols_qualname_trgm ON code.symbols USING gin (lower(qualname) gin_trgm_ops) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS symbols_path ON code.symbols (repo, path) WHERE valid_to IS NULL;

CREATE TABLE IF NOT EXISTS code.chunks (
  id             bigserial PRIMARY KEY,
  repo           text NOT NULL REFERENCES code.repos(slug) ON DELETE CASCADE,
  file_id        bigint NOT NULL REFERENCES code.files(id) ON DELETE CASCADE,
  symbol_key     text NOT NULL,        -- symbol key or 'file:<path>'
  path           text NOT NULL,
  start_line     int NOT NULL,
  end_line       int NOT NULL,
  text           text NOT NULL,
  content_sha256 text NOT NULL,
  tokens         tsvector,             -- code-aware tokens ('simple' config), see brain.code.text
  valid_from     timestamptz NOT NULL DEFAULT now(),
  valid_to       timestamptz
);
CREATE INDEX IF NOT EXISTS chunks_repo_current ON code.chunks (repo) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS chunks_tokens ON code.chunks USING gin (tokens) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS chunks_symbol ON code.chunks (repo, symbol_key) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS chunks_sha ON code.chunks (content_sha256);

CREATE TABLE IF NOT EXISTS code.edges (
  repo           text NOT NULL REFERENCES code.repos(slug) ON DELETE CASCADE,
  src            text NOT NULL,        -- symbol key | 'file:<path>' | 'mem:<id>'
  dst            text NOT NULL,
  kind           text NOT NULL,        -- contains calls references imports implements | cochanged | coactivated semantic applies_to failed_with
  weight         real NOT NULL DEFAULT 1.0,
  count          int  NOT NULL DEFAULT 1,
  path           text,
  line           int,
  evidence       int  NOT NULL DEFAULT 0,   -- Hebbian evidence count (MDEMG)
  last_activated timestamptz,
  created_at     timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (repo, src, dst, kind)
);
CREATE INDEX IF NOT EXISTS edges_dst ON code.edges (repo, dst, kind);
CREATE INDEX IF NOT EXISTS edges_src ON code.edges (repo, src, kind);

CREATE TABLE IF NOT EXISTS code.failures (      -- GraphKV failure memory, keyed to graph nodes
  id          bigserial PRIMARY KEY,
  repo        text NOT NULL REFERENCES code.repos(slug) ON DELETE CASCADE,
  signature   text NOT NULL,
  command     text NOT NULL,
  files       text[] NOT NULL DEFAULT '{}',
  symbols     text[] NOT NULL DEFAULT '{}',
  excerpt     text,
  resolution  text,                       -- what fixed it, if known
  seen_count  int NOT NULL DEFAULT 1,
  first_seen  timestamptz NOT NULL DEFAULT now(),
  last_seen   timestamptz NOT NULL DEFAULT now(),
  UNIQUE (repo, signature)
);
