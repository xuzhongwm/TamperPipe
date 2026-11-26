# Shared by the launchers (sourced, not run): environment and GPU scheduling on GPUs shared with other users.
#
#   PY           Python with TamperPipe's dependencies                    (default: python)
#   GPU_IDLE_MB  a GPU with less memory in use than this counts as idle  (default: 1000)
#   GPU_SETTLE   seconds a GPU must stay idle before it is taken          (default: 60)
#   GPU_POLL     seconds between two looks at the GPUs                    (default: 240)
#   GPU_LOCKS    lock directory: two launchers never take the same GPU    (default: /tmp/tamperpipe_gpu_locks_$USER)
#   ATTEMPTS     tries per command / stage, RETRY_WAIT seconds between    (default: 5, 300)

PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
GPU_IDLE_MB=${GPU_IDLE_MB:-1000}
GPU_SETTLE=${GPU_SETTLE:-60}
GPU_POLL=${GPU_POLL:-240}
GPU_LOCKS=${GPU_LOCKS:-/tmp/tamperpipe_gpu_locks_$USER}
ATTEMPTS=${ATTEMPTS:-5}
RETRY_WAIT=${RETRY_WAIT:-300}

logs_dir() {  # logs_dir <type>: <out>/<type>/logs, created
  local dir
  dir=$("$PY" -c "from tamperpipe.core.config import type_dir; print(type_dir('out', '$1') / 'logs')") || return 1
  mkdir -p "$dir" && echo "$dir"
}

idle_gpus() {  # ids of the idle GPUs (no compute process, little memory in use), one per line
  local busy
  if ! nvidia-smi -L > /dev/null 2>&1; then
    idle_gpus_without_nvml
    return
  fi
  busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | sort -u | tr '\n' ' ' || true)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits 2>/dev/null |
    awk -F', ' -v busy="$busy" -v max="$GPU_IDLE_MB" 'index(busy, $2) == 0 && $3 < max {print $1}' || true
}

idle_gpus_without_nvml() {  # when nvidia-smi fails (e.g. a driver / NVML library version mismatch)
  # Memory in use < GPU_IDLE_MB (this probe's own context included), from the CUDA driver API: there is no process
  # list without NVML. Opens a primary context on each GPU for a moment; a GPU too full for one counts as busy.
  env -u CUDA_VISIBLE_DEVICES GPU_IDLE_MB="$GPU_IDLE_MB" "$PY" - <<'PYEOF' 2>/dev/null || true
import ctypes, os
cu = ctypes.CDLL("libcuda.so.1")
assert cu.cuInit(0) == 0
n = ctypes.c_int()
cu.cuDeviceGetCount(ctypes.byref(n))
for i in range(n.value):
    dev, ctx, free, total = ctypes.c_int(), ctypes.c_void_p(), ctypes.c_size_t(), ctypes.c_size_t()
    if cu.cuDeviceGet(ctypes.byref(dev), i) or cu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev):
        continue
    try:
        if cu.cuCtxPushCurrent_v2(ctx) == 0:
            ok = cu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)) == 0
            cu.cuCtxPopCurrent_v2(ctypes.byref(ctypes.c_void_p()))
            if ok and total.value - free.value < int(os.environ["GPU_IDLE_MB"]) * 2**20:
                print(i)
    finally:
        cu.cuDevicePrimaryCtxRelease_v2(dev)
PYEOF
}

is_idle() {  # is_idle <gpu id>
  [[ " $(idle_gpus | tr '\n' ' ') " == *" $1 "* ]]
}

run_on_idle_gpu() {  # run_on_idle_gpu <log file> <command...>: wait for an idle GPU, run the command on it
  local log=$1 id lock rc
  shift
  mkdir -p "$GPU_LOCKS"
  while :; do
    for id in $(idle_gpus); do
      exec {lock}> "$GPU_LOCKS/gpu$id"
      # Take the GPU if no other launcher holds it and it is still idle after GPU_SETTLE seconds
      # (a GPU also looks idle for a few seconds while a job moves from one stage to the next).
      if flock -n "$lock" && sleep "$GPU_SETTLE" && is_idle "$id"; then
        echo "$(date) GPU $id: $*"
        CUDA_VISIBLE_DEVICES=$id "$@" >> "$log" 2>&1  # the job inherits the lock and holds it until it exits
        rc=$?
        exec {lock}>&-
        return $rc
      fi
      exec {lock}>&-
    done
    sleep "$GPU_POLL"
  done
}
