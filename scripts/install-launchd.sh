#!/usr/bin/env bash
# Render ~/brain/launchd/*.plist templates (replace __HOME__) into ~/Library/LaunchAgents and (re)load them.
# Usage: install-launchd.sh [label ...]   (default: all)
set -euo pipefail
SRC="$HOME/brain/launchd"; DST="$HOME/Library/LaunchAgents"; mkdir -p "$DST" "$HOME/Library/Logs/brain"
labels=("$@"); if [ ${#labels[@]} -eq 0 ]; then for f in "$SRC"/*.plist; do labels+=("$(basename "$f" .plist)"); done; fi
for l in "${labels[@]}"; do
  sed "s#__HOME__#$HOME#g" "$SRC/$l.plist" > "$DST/$l.plist"
  plutil -lint -s "$DST/$l.plist"
  launchctl bootout "gui/$(id -u)/$l" 2>/dev/null || true
  launchctl bootstrap "gui/$(id -u)" "$DST/$l.plist"
  echo "loaded $l"
done
