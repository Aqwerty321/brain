#!/usr/bin/env bash
# Remove only what `brain install` added. Never deletes data (Postgres, mirror, backups, models).
exec "$HOME/brain/bin/brain" uninstall "$@"
