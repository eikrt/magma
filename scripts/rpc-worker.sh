#!/usr/bin/env bash
# Start a worker that lends this machine's GPU to scripts/rpc-main.sh on another machine.
#
#   scripts/rpc-worker.sh ADDRESS [magma rpc-server options...]
#
# ADDRESS is this machine's address to listen on, such as 192.168.1.20. There is no
# authentication or encryption: use it only in a network you trust. Context size and slots
# are set by the main machine.
#
# Environment: PORT (50052).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

if [[ $# -lt 1 || "$1" == -* ]]; then
  echo "usage: $0 ADDRESS [magma rpc-server options...]" >&2
  exit 2
fi
address="$1"
shift

run_magma magma-cli rpc-server --host "$address" --port "${PORT:-50052}" "$@"
