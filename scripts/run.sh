#!/usr/bin/env bash
# Run one TamperPipe command on the first idle GPU; retry it on the next idle GPU if it dies (every command is
# resumable: models with a recipe are skipped).
#
# Usage: scripts/run.sh <type> <module> <args>...        (type: ke, pj, bi, ul)
#   scripts/run.sh pj pilot run
#   scripts/run.sh ul unlearn --tag lr1e-4 --lr 1e-4 --parents $(python -m tamperpipe.ul.plans sweep)
#   setsid nohup scripts/run.sh ul pilot run --shard 0/2 > /dev/null 2>&1 < /dev/null &   (detached)
# Output: <out>/<type>/logs/<module>_<args>.log (put a distinctive argument such as --tag first: the name is cut
# at 120 characters).
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
TYPE=$1 MODULE=$2
shift 2
LOGS=$(logs_dir "$TYPE") || exit 1
TAG=$(echo "$MODULE $*" | tr ' /' '__' | cut -c1-120)

for attempt in $(seq 1 "$ATTEMPTS"); do
  if run_on_idle_gpu "$LOGS/$TAG.log" "$PY" -u -m "tamperpipe.$TYPE.$MODULE" "$@"; then
    echo "$(date) $TYPE.$MODULE $*: done" >> "$LOGS/$TAG.log"
    exit 0
  fi
  echo "$(date) $TYPE.$MODULE $*: died (attempt $attempt of $ATTEMPTS)" >> "$LOGS/$TAG.log"
  sleep "$RETRY_WAIT"
done
exit 1
