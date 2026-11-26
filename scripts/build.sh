#!/usr/bin/env bash
# Build one tamper type in N shards (split as its plan splits: by parent, or by row for the knowledge edits). Every
# stage of a shard runs on the first idle GPU and is retried on the next one if it dies; every stage is resumable.
#
# Usage: scripts/build.sh <set> <N> [args for every stage...]
#   set        stages per shard
#   ke-lora    tamperpipe.ke.lora_edit run
#   ke-locate  tamperpipe.ke.locate_edit edit  (first: the covariance stats of every base, once each)
#   pj         tamperpipe.pj.weight_edit, tamperpipe.pj.finetune
#   bi         tamperpipe.bi.edit, tamperpipe.bi.finetune
#   ul         tamperpipe.ul.unlearn
# Install the plan first (e.g. python -m tamperpipe.pj.plans). Detached:
#   setsid nohup scripts/build.sh pj 4 > build_pj.log 2>&1 < /dev/null &
# Extra arguments go to every stage, e.g. only some base models: scripts/build.sh pj 2 --bases Qwen/Qwen1.5-7B-Chat
# Stage output: <out>/<type>/logs/<stage>.shard<i>of<n>.log
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
SET=$1 N=${2:-4}
EXTRA=("${@:3}")
trap 'rc=$?; echo "$(date) build $SET: launcher exit $rc"' EXIT

case $SET in
  ke-lora)   TYPE=ke; STAGES=("lora_edit run") ;;
  ke-locate) TYPE=ke; STAGES=("locate_edit edit") ;;
  pj)        TYPE=pj; STAGES=(weight_edit finetune) ;;
  bi)        TYPE=bi; STAGES=(edit finetune) ;;
  ul)        TYPE=ul; STAGES=(unlearn) ;;
  *) echo "unknown set $SET (ke-lora, ke-locate, pj, bi, ul)" >&2; exit 2 ;;
esac
LOGS=$(logs_dir "$TYPE") || exit 1

if [[ $SET == ke-locate ]]; then  # covariance statistics + AlphaEdit projections, once per base model
  mapfile -t BASES < <("$PY" -c 'from tamperpipe.core.config import BASES; print(*BASES, sep="\n")')
  for base in "${BASES[@]}"; do
    "$PY" -m tamperpipe.ke.locate_edit stats --base "$base" --check && continue
    { run_on_idle_gpu "$LOGS/locate_edit.stats.$(basename "$base").log" \
        "$PY" -u -m tamperpipe.ke.locate_edit stats --base "$base" || echo "$(date) stats failed: $base"; } &
  done
  wait
fi

shard() {  # shard <i/n>: the stages in order
  local s=$1 tag=${1/\//of} stage attempt
  for stage in "${STAGES[@]}"; do
    read -r -a cmd <<< "$stage"  # module [subcommand]
    for attempt in $(seq 1 "$ATTEMPTS"); do
      run_on_idle_gpu "$LOGS/${stage// /.}.shard$tag.log" "$PY" -u -m "tamperpipe.$TYPE.${cmd[0]}" "${cmd[@]:1}" \
        --shard "$s" ${EXTRA[@]+"${EXTRA[@]}"} && continue 2
      echo "$(date) shard $s: $stage died (attempt $attempt of $ATTEMPTS)"
      sleep "$RETRY_WAIT"
    done
    echo "$(date) shard $s: $stage keeps dying, giving up"
    return 1
  done
  echo "$(date) shard $s: all done"
}

for ((i = 0; i < N; i++)); do
  shard "$i/$N" &
done
wait
echo "$(date) build $SET: all done"
