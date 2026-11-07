#!/usr/bin/env bash
# Cross-architecture panel lane: scores every set listed in outputs/cross_arch/sets.tsv (<name>\t<eval_data dir>) with
# scripts/eval_cross_arch.py (RN50, ConvNeXt-T, Swin-T × seeds 0–2; finished cells are skipped). Runs next to the
# training queue on the same GPU; exits when every listed set is complete. Re-launch after appending sets.
set -euo pipefail
cd "$(dirname "$0")/.."
while IFS=$'\t' read -r name data; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  uv run python scripts/eval_cross_arch.py --data "$data" --name "$name"
done < outputs/cross_arch/sets.tsv
echo "panel done $(date -Is)"
