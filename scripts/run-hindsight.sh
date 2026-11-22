#!/usr/bin/env bash
# launchd entrypoint for Hindsight: load config + secrets, build the DB URL, exec the API.
set -euo pipefail
set -a
. "$HOME/brain/config/hindsight.env"
. "$HOME/brain/config/secrets.env"
# optional runtime override (used by the LLM bake-off; absent in normal operation)
[ -f "$HOME/brain/config/hindsight.override.env" ] && . "$HOME/brain/config/hindsight.override.env"
set +a
# Qwen3-Embedding query instruction (needs a literal newline, so set here, not in the env file)
export HINDSIGHT_API_EMBEDDINGS_QUERY_PREFIX=$'Instruct: Given a question about past work, retrieve the memories (facts, decisions, preferences, observations) that answer it\nQuery: '
export HINDSIGHT_API_DATABASE_URL="postgresql://brain_hindsight:${PG_HINDSIGHT_PASSWORD}@127.0.0.1:5432/brain"
unset PG_HINDSIGHT_PASSWORD PG_GATEWAY_PASSWORD
exec "$HOME/brain/.venvs/hindsight/bin/hindsight-api" --host 127.0.0.1 --port 8888 --no-access-log
