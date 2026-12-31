#!/bin/bash
# Starts the server in the foreground (Ctrl-C stops it):   bash serve.sh [original|fast] [more server options]
#   original  the page is read as it is
#   fast      margins cut, oversized text reduced, endless repetition stopped and read again
# INT8=1 before the command uses the INT8 weights (faster, small loss):   INT8=1 bash serve.sh fast
# DRY=1 only prints the command. Settings: config.env
set -e; cd "$(dirname "$(readlink -f "$0")")"; . ./config.env; mode=${1:-fast}; [ $# -gt 0 ] && shift
case $mode in original) x="--loops 1";; fast) x="--loops 2 --maxpix 36 --fit 64:14:24 --reread 2";; *) echo "mode: original or fast"; exit 1;; esac
rungs=; for s in 256:8:2 192:8:2 128:8:1 96:8:1 64:8:1 32:8:1 16:8:1 8:8:1; do [ "${s%%:*}" -le "$SLOTS" ] && rungs="$rungs,$s"; done
[ "${rungs:1:${#SLOTS}}" = "$SLOTS" ] || { echo "SLOTS: 256, 192 or 128"; exit 1; }
case ${INT8:-0} in 0) g=gemm;; 1) g=gemm8; x="$x --pf8 1,7"; f="${INT8_FILE:-$MODEL_DIR/int8/atocr-int8.safetensors}"; [ -f "$f" ] || { echo "no INT8 weights: $f"; exit 1; };; *) echo "INT8: 0 or 1"; exit 1;; esac
[ -f "$MODEL_DIR/model.safetensors" ] || { echo "no model.safetensors in $MODEL_DIR: set MODEL_DIR (config.env)"; exit 1; }
export MODEL_DIR="$(readlink -f "$MODEL_DIR")" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=8.0
find src -name '*.so' -exec touch {} +      # git does not keep file times; without this the compiled kernels look older than their sources
[ -n "$DRY" ] || rm -f build/*/lock      # left behind when the first start is interrupted while it compiles; the next start would wait for it forever
set -- ${PYTHON:-python} -u src/server/one.py --port $PORT --B $SLOTS --rungs ${rungs:1} --prefill native --pcap 8960 --icap 8192 $x --pages 6 --group 6 --mpatch 72000 --mtok 21500 --ctx 1 --burst_every 48 --burst_first 2048 --burst_most 4096 --workers 6 --hooks gdnz9,head,attnz8,attnx,accept,select,$g,draft "$@"
[ -n "$DRY" ] && { echo "$@"; exit 0; }; exec "$@"
