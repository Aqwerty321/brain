#!/usr/bin/env bash
# Render ~/brain/launchd/*.plist templates (replace __HOME__) into ~/Library/LaunchAgents and load them.
# Idempotent: an agent whose rendered plist is unchanged and that is already loaded is left running.
# Usage: install-launchd.sh [--force] [label ...]   (default: all)
set -euo pipefail
FORCE=0; [ "${1:-}" = "--force" ] && { FORCE=1; shift; }
SRC="$HOME/brain/launchd"; DST="$HOME/Library/LaunchAgents"; mkdir -p "$DST" "$HOME/Library/Logs/brain"
labels=("$@"); if [ ${#labels[@]} -eq 0 ]; then for f in "$SRC"/*.plist; do labels+=("$(basename "$f" .plist)"); done; fi
for l in "${labels[@]}"; do
  tmp="$(mktemp)"; sed "s#__HOME__#$HOME#g" "$SRC/$l.plist" > "$tmp"; plutil -lint -s "$tmp"
  loaded=0; launchctl print "gui/$(id -u)/$l" >/dev/null 2>&1 && loaded=1
  if [ $FORCE -eq 0 ] && [ $loaded -eq 1 ] && cmp -s "$tmp" "$DST/$l.plist"; then
    echo "unchanged $l"; rm -f "$tmp"; continue
  fi
  mv "$tmp" "$DST/$l.plist"
  launchctl bootout "gui/$(id -u)/$l" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$DST/$l.plist"
  echo "loaded $l"
done
