-- GraphKV multi-agent lifecycle: atomic generations, robust indexing manifest,
-- explicit exclusions, shared retrieval cache, agent sessions, and writeback provenance/dedup.

-- 1. Repository generation & synchronization state
ALTER TABLE code.repos
  ADD COLUMN IF NOT EXISTS active_generation bigint NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS schema_version int NOT NULL DEFAULT 1,
  ADD COLUMN IF NOT EXISTS sync_status text NOT NULL DEFAULT 'ready',
  ADD COLUMN IF NOT EXISTS last_sync_error text,
  ADD COLUMN IF NOT EXISTS last_preflight_at timestamptz,
  ADD COLUMN IF NOT EXISTS repo_identity text;

CREATE TABLE IF NOT EXISTS code.generations (
  repo              text NOT NULL REFERENCES code.repos(slug) ON DELETE CASCADE,
  generation        bigint NOT NULL,
  status            text NOT NULL DEFAULT 'building',   -- building | validated | published | failed | superseded
  head_commit       text,
  manifest_sha256   text,
  schema_version    int NOT NULL DEFAULT 1,
  files_inventoried int NOT NULL DEFAULT 0,
  files_parsed      int NOT NULL DEFAULT 0,
  files_represented int NOT NULL DEFAULT 0,
  files_partial     int NOT NULL DEFAULT 0,
  files_failed      int NOT NULL DEFAULT 0,
  files_excluded    int NOT NULL DEFAULT 0,
  symbols_count     int NOT NULL DEFAULT 0,
  chunks_count      int NOT NULL DEFAULT 0,
  edges_count       int NOT NULL DEFAULT 0,
  bm25_path         text,
  started_at        timestamptz NOT NULL DEFAULT now(),
  published_at      timestamptz,
  error             text,
  PRIMARY KEY (repo, generation)
);
CREATE INDEX IF NOT EXISTS generations_published ON code.generations (repo, status, generation DESC);

-- Backfill generation 1 for already-indexed repositories
UPDATE code.repos
   SET active_generation = 1,
       repo_identity = coalesce(repo_identity, slug || ':' || root)
 WHERE active_generation = 0 AND indexed_at IS NOT NULL;

INSERT INTO code.generations (repo, generation, status, head_commit, schema_version, published_at)
SELECT slug, active_generation, 'published', head_commit, schema_version, coalesce(indexed_at, now())
  FROM code.repos
 WHERE active_generation > 0
ON CONFLICT (repo, generation) DO NOTHING;

-- 2. Robust indexing manifest on code.files
ALTER TABLE code.files
  ADD COLUMN IF NOT EXISTS file_identity text,
  ADD COLUMN IF NOT EXISTS mtime_ns bigint,
  ADD COLUMN IF NOT EXISTS size_bytes bigint,
  ADD COLUMN IF NOT EXISTS file_kind text NOT NULL DEFAULT 'code',
  ADD COLUMN IF NOT EXISTS is_symlink boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS symlink_target text,
  ADD COLUMN IF NOT EXISTS is_hidden boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS is_generated boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS is_binary boolean NOT NULL DEFAULT false,
  ADD COLUMN IF NOT EXISTS last_sync_generation bigint NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS indexing_status text NOT NULL DEFAULT 'represented',
  ADD COLUMN IF NOT EXISTS extraction_status text NOT NULL DEFAULT 'ok',
  ADD COLUMN IF NOT EXISTS extraction_error text,
  ADD COLUMN IF NOT EXISTS entity_count int NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS edge_count int NOT NULL DEFAULT 0,
  ADD COLUMN IF NOT EXISTS last_synced_at timestamptz,
  ADD COLUMN IF NOT EXISTS renamed_from text;

CREATE INDEX IF NOT EXISTS files_manifest_status
  ON code.files (repo, indexing_status) WHERE valid_to IS NULL;

-- 3. Explicit, auditable exclusion manifest
CREATE TABLE IF NOT EXISTS code.manifest_exclusions (
  repo        text NOT NULL REFERENCES code.repos(slug) ON DELETE CASCADE,
  path        text NOT NULL,
  reason      text NOT NULL,
  file_kind   text NOT NULL DEFAULT 'other',
  size_bytes  bigint,
  mtime_ns    bigint,
  generation  bigint NOT NULL DEFAULT 0,
  recorded_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (repo, path)
);

-- 4. Shared cross-agent retrieval cache (keyed by repo + generation + normalized query)
CREATE TABLE IF NOT EXISTS brain.retrieval_cache (
  cache_key  text PRIMARY KEY,
  repo       text,
  generation bigint NOT NULL DEFAULT 0,
  kind       text NOT NULL,
  summary    jsonb NOT NULL,
  hits_count int NOT NULL DEFAULT 0,
  hit_count  int NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(),
  expires_at timestamptz NOT NULL
);
CREATE INDEX IF NOT EXISTS retrieval_cache_repo ON brain.retrieval_cache (repo, generation, expires_at);

-- 5. Multi-client agent sessions (Claude Code, Codex, generic MCP clients)
CREATE TABLE IF NOT EXISTS brain.agent_sessions (
  session_key     text PRIMARY KEY,   -- "<client>:<session_id>:<agent_id>"
  client          text NOT NULL DEFAULT 'mcp',
  session_id      text NOT NULL,
  agent_id        text NOT NULL DEFAULT '',
  repo            text,
  last_generation bigint NOT NULL DEFAULT 0,
  seen_facts      jsonb NOT NULL DEFAULT '[]'::jsonb,
  preflight_count int NOT NULL DEFAULT 0,
  created_at      timestamptz NOT NULL DEFAULT now(),
  last_seen_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS agent_sessions_repo ON brain.agent_sessions (repo, last_seen_at DESC);

-- 6. Writeback deduplication and source-backed provenance on brain.memory_docs
ALTER TABLE brain.memory_docs
  ADD COLUMN IF NOT EXISTS content_sha256 text,
  ADD COLUMN IF NOT EXISTS provenance jsonb NOT NULL DEFAULT '{}'::jsonb,
  ADD COLUMN IF NOT EXISTS confidence real NOT NULL DEFAULT 1.0,
  ADD COLUMN IF NOT EXISTS seen_count int NOT NULL DEFAULT 1;

UPDATE brain.memory_docs
   SET content_sha256 = encode(sha256(convert_to(lower(regexp_replace(trim(content), '\s+', ' ', 'g')), 'UTF8')), 'hex')
 WHERE content_sha256 IS NULL;

CREATE INDEX IF NOT EXISTS memory_docs_dedup
  ON brain.memory_docs (bank, content_sha256)
  WHERE status IN ('provisional', 'approved');
