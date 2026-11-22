-- Docs layer: PageIndex-style trees. Claude walks the tree (doc_tree/doc_read); recall searches nodes.
CREATE TABLE IF NOT EXISTS docs.documents (
  id          bigserial PRIMARY KEY,
  path        text NOT NULL,
  repo        text,                     -- NULL = global doc
  rel_path    text,                     -- path relative to repo root
  title       text NOT NULL,
  kind        text NOT NULL DEFAULT 'md',
  sha256      text NOT NULL,
  line_count  int,
  indexed_at  timestamptz NOT NULL DEFAULT now(),
  valid_to    timestamptz
);
CREATE UNIQUE INDEX IF NOT EXISTS documents_current ON docs.documents (path) WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS documents_repo ON docs.documents (repo) WHERE valid_to IS NULL;

CREATE TABLE IF NOT EXISTS docs.nodes (
  id          bigserial PRIMARY KEY,
  doc_id      bigint NOT NULL REFERENCES docs.documents(id) ON DELETE CASCADE,
  node_id     text NOT NULL,            -- '0001' … (PageIndex style), unique per document
  parent      text,
  level       int NOT NULL,
  title       text NOT NULL,
  start_line  int NOT NULL,             -- section's own text
  end_line    int NOT NULL,
  subtree_end int NOT NULL,             -- end of the section including children
  text        text NOT NULL,
  lead        text,                     -- first sentence(s): free fallback summary
  summary     text,                     -- LLM summary (local model, on demand)
  tsv         tsvector,
  UNIQUE (doc_id, node_id)
);
CREATE INDEX IF NOT EXISTS nodes_tsv ON docs.nodes USING gin (tsv);
