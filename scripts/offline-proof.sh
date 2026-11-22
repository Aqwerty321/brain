#!/usr/bin/env bash
# Offline proof (master prompt §1). Run it YOURSELF with Wi-Fi off (and Ethernet unplugged): Claude Code
# can't work offline, but brain must. It restarts every brain service while offline (catches start-up
# network dependencies), exercises every layer over the real MCP path (recall, code_context, retain ->
# local LLM extraction -> forget), runs the test suite, and checks that no brain process holds a
# non-loopback socket. Log: ~/Library/Logs/brain/offline-proof-<timestamp>.log
set -uo pipefail
B="$HOME/brain"; PY="$B/.venvs/brain/bin/python"; UIDN=$(id -u)
LOG="$HOME/Library/Logs/brain/offline-proof-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$LOG") 2>&1
fail=0
step() { echo; echo "== $*"; }
ok()   { echo "PASS: $*"; }
bad()  { echo "FAIL: $*"; fail=1; }
mcp()  { "$PY" "$B/scripts/mcp_call.py" "$@" 2>&1 | grep -v '^HTTP Request'; }

step "1. the network is really off"
if [ "${BRAIN_PROOF_SKIP_NETCHECK:-0}" = "1" ]; then
  echo "SKIPPED (BRAIN_PROOF_SKIP_NETCHECK=1: rehearsal while online; this run proves nothing about offline)"
elif curl -s -m 5 -o /dev/null https://www.apple.com; then
  echo "ABORT: the internet is reachable. Turn Wi-Fi off (and unplug Ethernet), then run this again."; exit 2
else
  ok "no internet"
fi

step "2. restart every brain service while offline"
for l in sh.brew.postgresql@18 com.brain.omlx com.brain.hindsight com.brain.gateway; do
  launchctl kickstart -k "gui/$UIDN/$l" && echo "restarted $l"
done
for i in $(seq 1 180); do
  curl -s -m 2 http://127.0.0.1:7777/health | grep -q '"ok":true' && curl -s -m 2 http://127.0.0.1:8888/health | grep -q healthy && break
  sleep 1
done
curl -s -m 2 http://127.0.0.1:7777/health | grep -q '"ok":true' && ok "gateway + hindsight healthy after ${i}s" || bad "services not healthy after 180 s"

step "3. brain doctor"
"$B/bin/brain" doctor && ok "doctor" || bad "doctor"

step "4. test suite"
(cd "$B/gateway" && ../.venvs/brain/bin/python -m pytest -q 2>&1 | tail -3) | tee /dev/stderr | grep -q " passed" && ok "tests" || bad "tests"

step "5. every layer over MCP"
out=$(mcp recall '{"query": "how is the recall gate chosen", "repo": "brain"}'); echo "$out" | head -4
echo "$out" | grep -q "^recall scope=" && ok "recall (memory+code+docs arms, reranker)" || bad "recall"
out=$(mcp code_context '{"query_or_symbol": "what calls rank_candidates", "repo": "brain"}'); echo "$out" | head -4
[ -n "$out" ] && ! echo "$out" | grep -qi "error" && ok "code_context" || bad "code_context"
out=$(mcp retain "{\"content\": \"Offline proof run at $(date +%FT%T): brain answered with the network off.\", \"kind\": \"observation\", \"repo\": \"brain\"}")
echo "$out"; doc=$(echo "$out" | grep -o 'brain-[0-9a-f]\{16\}' | head -1)
if [ -n "$doc" ]; then
  ok "retain stored $doc"
  set -a; . "$B/config/secrets.env"; set +a
  for i in $(seq 1 120); do
    n=$(PGPASSWORD="$PG_HINDSIGHT_PASSWORD" /opt/homebrew/opt/postgresql@18/bin/psql -h 127.0.0.1 -U brain_hindsight -d brain -Atc \
        "select count(*) from hindsight.memory_units where document_id='$doc'")
    [ "${n:-0}" -gt 0 ] && break; sleep 5
  done
  [ "${n:-0}" -gt 0 ] && ok "local LLM extracted $n fact(s) offline in ~$((i*5)) s" || bad "no extraction within 10 min"
  mcp forget "{\"memory_id\": \"$doc\", \"reason\": \"offline-proof test write\"}"
else
  bad "retain"
fi

step "6. no brain process talks to anything but loopback"
pids=""
for l in sh.brew.postgresql@18 com.brain.omlx com.brain.hindsight com.brain.gateway; do
  p=$(launchctl print "gui/$UIDN/$l" 2>/dev/null | awk '/\tpid = /{print $3; exit}')
  [ -n "$p" ] && pids="$pids $p $(pgrep -P "$p" | tr '\n' ' ')"
done
ext=$(for p in $pids; do lsof -nP -a -p "$p" -i 2>/dev/null | awk 'NR>1'; done | grep -vE '127\.0\.0\.1|\[::1\]|localhost|\*:\*' || true)   # *:* = unbound UDP (resolver); a *:<port> listener IS reported
if [ -z "$ext" ]; then ok "no non-loopback sockets (pids:$pids)"; else bad "non-loopback sockets:"; echo "$ext"; fi
echo "-- nettop snapshot (all processes, for the record):"
nettop -P -L 1 -n -J bytes_in,bytes_out 2>/dev/null | head -25

step "RESULT"
if [ $fail -eq 0 ]; then echo "OFFLINE PROOF: PASS"; else echo "OFFLINE PROOF: FAIL (see above)"; fi
echo "log: $LOG"
exit $fail
