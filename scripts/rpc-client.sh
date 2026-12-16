#!/usr/bin/env bash
# Start the HTTP server with the first layers of the model on remote workers, which
# scripts/rpc-server.sh starts. Run this on the machine that has the model file.
#
#   scripts/rpc-client.sh MODEL.gguf HOST[:PORT][,HOST[:PORT]...] [magma-server options...]
#
# Environment: CTX (context per slot, 16384), SLOTS (4), HOST (127.0.0.1), PORT (8080).
set -euo pipefail

if [[ $# -lt 2 || "$1" == -* || "$2" == -* ]]; then
  echo "usage: $0 MODEL.gguf HOST[:PORT][,HOST[:PORT]...] [magma-server options...]" >&2
  exit 2
fi
model="$1"
workers="$2"
shift 2

exec "$(dirname "${BASH_SOURCE[0]}")/standalone.sh" "$model" --rpc "$workers" "$@"
