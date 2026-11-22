#!/usr/bin/env bash
# Reboot test (master prompt §4): after a reboot + login, every brain service must have come back by itself.
# Checks each LaunchAgent's process started AFTER boot (launchd brought it up, nobody else), then doctor
# and one live recall. Log: ~/Library/Logs/brain/reboot-check-<timestamp>.log
set -uo pipefail
B="$HOME/brain"; UIDN=$(id -u)
LOG="$HOME/Library/Logs/brain/reboot-check-$(date +%Y%m%d-%H%M%S).log"
exec > >(tee "$LOG") 2>&1
fail=0
boot=$(sysctl -n kern.boottime | sed -E 's/^\{ sec = ([0-9]+),.*/\1/')
echo "booted: $(date -r "$boot")   uptime: $(uptime | sed -E 's/.*up ([^,]+),.*/\1/')"
for l in sh.brew.postgresql@18 com.brain.omlx com.brain.hindsight com.brain.gateway com.brain.nightly; do
  info=$(launchctl print "gui/$UIDN/$l" 2>/dev/null)
  if [ -z "$info" ]; then echo "FAIL: $l not loaded"; fail=1; continue; fi
  pid=$(echo "$info" | awk '/\tpid = /{print $3; exit}')
  if [ "$l" = "com.brain.nightly" ]; then echo "PASS: $l loaded (calendar job, runs 03:30)"; continue; fi
  if [ -z "$pid" ]; then echo "FAIL: $l loaded but not running"; fail=1; continue; fi
  started=$(date -j -f "%a %b %d %T %Y" "$(ps -o lstart= -p "$pid" | sed 's/  */ /g')" +%s 2>/dev/null || echo 0)
  if [ "$started" -ge "$boot" ]; then echo "PASS: $l pid $pid started $(( started - boot )) s after boot"
  else echo "FAIL: $l pid $pid predates this boot"; fail=1; fi
done
"$B/bin/brain" doctor || fail=1
"$B/.venvs/brain/bin/python" "$B/scripts/mcp_call.py" recall '{"query": "what does the nightly job do", "repo": "brain"}' 2>&1 \
  | grep -v '^HTTP Request' | head -3 | grep -q '^recall scope=' && echo "PASS: live recall" || { echo "FAIL: live recall"; fail=1; }
[ $fail -eq 0 ] && echo "REBOOT CHECK: PASS" || echo "REBOOT CHECK: FAIL"
echo "log: $LOG"; exit $fail
