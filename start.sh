#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ ! -e .env ]; then
  umask 077
  db=$(openssl rand -hex 24)
  jwt=$(openssl rand -hex 32)
  admin=$(openssl rand -hex 16)
  (set -C; printf 'POSTGRES_PASSWORD=%s\nJWT_SECRET=%s\nADMIN_PASSWORD=%s\n' "$db" "$jwt" "$admin" > .env)
fi
exec docker compose up --build "$@"
