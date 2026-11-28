-- Coverage-based test mapping (brain/code/coverage_map.py): which tests executed each line, from one run of the repo's
-- test suite under pytest-cov contexts. An inverted index: line -> test indexes; files' sha256 at run time mark staleness.
CREATE TABLE IF NOT EXISTS code.cov_tests (
  repo    text NOT NULL,
  idx     int  NOT NULL,
  node_id text NOT NULL,
  PRIMARY KEY (repo, idx)
);
CREATE TABLE IF NOT EXISTS code.cov_lines (
  repo  text  NOT NULL,
  path  text  NOT NULL,
  line  int   NOT NULL,
  tests int[] NOT NULL,
  PRIMARY KEY (repo, path, line)
);
CREATE TABLE IF NOT EXISTS code.cov_runs (
  repo    text PRIMARY KEY,
  ran_at  timestamptz NOT NULL,
  tests   int NOT NULL,
  seconds int,
  summary text,
  files   jsonb NOT NULL DEFAULT '{}'   -- path -> sha256 when measured
);
