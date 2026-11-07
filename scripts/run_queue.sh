#!/usr/bin/env bash
# File-based GPU run queue. Each line of outputs/queue/pending.tsv is "<run name>\t<shell command>"; the runner
# waits until no distillation/selection job is on the GPU, pops the first line, starts the official-eval watcher
# for outputs/runs/<name>, runs the command, and appends the outcome to outputs/queue/history.tsv.
# Edit pending.tsv freely while it runs (lines are read one at a time). Exits when pending.tsv is empty.
set -uo pipefail
cd "$(dirname "$0")/.."
Q=outputs/queue
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
touch "$Q/pending.tsv" "$Q/history.tsv"
gpu_busy() { pgrep -f "python3? scripts/(distill_|select_)" >/dev/null; }
while true; do
  while gpu_busy; do sleep 30; done
  line=$(flock "$Q/pending.tsv" sh -c 'head -n1 "$0"; sed -i 1d "$0"' "$Q/pending.tsv")
  [ -z "$line" ] && break
  name=${line%%$'\t'*}
  cmd=${line#*$'\t'}
  mkdir -p "outputs/runs/$name"
  echo -e "$name\tstart\t$(date -Is)\t$cmd" >> "$Q/history.tsv"
  uv run python scripts/watch_official_eval.py "outputs/runs/$name" --poll 20 > "outputs/runs/$name/watch.log" 2>&1 &
  watcher=$!
  bash -c "$cmd" > "outputs/runs/$name/stdout.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then kill $watcher 2>/dev/null; else wait $watcher; fi
  echo -e "$name\tend\t$(date -Is)\texit=$rc" >> "$Q/history.tsv"
done
