#!/usr/bin/env bash
# Start the HTTP server with the whole model on this machine.
#
#   scripts/standalone.sh MODEL.gguf [magma-server options...]
#
# Environment: CTX (context per slot, 16384), SLOTS (4), HOST (127.0.0.1), PORT (8080).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ $# -lt 1 || "$1" == -* ]]; then
  echo "usage: $0 MODEL.gguf [magma-server options...]" >&2
  exit 2
fi
model="$1"
shift

run_magma magma-server -m "$model" -c "${CTX:-16384}" --slots "${SLOTS:-4}" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
