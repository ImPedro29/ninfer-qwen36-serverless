#!/bin/bash
set -euo pipefail

MODEL=/opt/ninfer/runtime/qwen3_6_35b_a3b.ninfer
MODEL_PARTS=/opt/ninfer/model-parts/qwen3_6_35b_a3b.ninfer.part-
SERVER=/opt/ninfer/bin/ninfer-serve
LOG_DIR=/var/log/ninfer
LOG_FILE="$LOG_DIR/server.log"

mkdir -p "$LOG_DIR"
: > "$LOG_FILE"

if [[ ! -f "$MODEL" ]]; then
  mkdir -p "$(dirname "$MODEL")"
  model_tmp="${MODEL}.tmp"
  cat "${MODEL_PARTS}"* > "$model_tmp"
  printf '%s  %s\n' \
    '1fb9ea0b5b8561e49d9604115ec89e5d9f2b6f6434e32c37c57fffd480a325d2' \
    "$model_tmp" | sha256sum -c -
  mv "$model_tmp" "$MODEL"
fi

"$SERVER" "$MODEL" \
  --host 127.0.0.1 \
  --port 18000 \
  --model-id qwen3.6-35b-a3b \
  --max-context 262144 \
  --prefill-chunk 1024 \
  --kv-dtype int8 \
  --spec dflash \
  --draft-tokens 7 \
  --lm-head-draft \
  --default-max-tokens 262144 \
  --greedy \
  --request-log-jsonl /var/log/ninfer/requests.jsonl \
  >> "$LOG_FILE" 2>&1 &
model_pid=$!

cleanup() {
  kill "$model_pid" 2>/dev/null || true
  if [[ -n "${worker_pid:-}" ]]; then
    kill "$worker_pid" 2>/dev/null || true
  fi
  wait "$model_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

/opt/ninfer-serverless/venv/bin/python /opt/ninfer-serverless/worker.py &
worker_pid=$!

while kill -0 "$model_pid" 2>/dev/null && kill -0 "$worker_pid" 2>/dev/null; do
  sleep 2
done

if ! kill -0 "$model_pid" 2>/dev/null; then
  echo "ninfer-serve: fatal: model process exited" | tee -a "$LOG_FILE"
fi
wait "$worker_pid"
