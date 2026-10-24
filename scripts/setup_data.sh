#!/usr/bin/env bash
# Download + extract the competition data into the canonical location and verify it.
# Usage: scripts/setup_data.sh            (target: $LANDCOVER_DATA or the default below)
# Needs: kaggle CLI with credentials (~/.kaggle/kaggle.json or KAGGLE_API_TOKEN) and the
# competition rules accepted on kaggle.com by the account owning those credentials.
set -euo pipefail

COMP="data-centric-land-cover-classification-challenge-26"
DATA="${LANDCOVER_DATA:-/kaggle/input/competitions/$COMP}"

command -v kaggle >/dev/null || { echo "kaggle CLI not found (uv tool install kaggle)"; exit 1; }
command -v unzip >/dev/null || { echo "unzip not found"; exit 1; }

mkdir -p "$DATA" || { echo "cannot create $DATA (try: sudo mkdir -p /kaggle && sudo chmod 777 /kaggle)"; exit 1; }
if [[ ! -f "$DATA/train.csv" ]]; then
  kaggle competitions download -c "$COMP" -p "$DATA"
  unzip -q "$DATA/$COMP.zip" -d "$DATA"
  rm "$DATA/$COMP.zip"
fi

# verify layout: counts must match the competition's data page
check() { local n; n=$(find "$DATA/$1" -maxdepth 1 -name '*.png' | wc -l); [[ "$n" == "$2" ]] || { echo "FAIL: $1 has $n png, expected $2"; exit 1; }; }
check train 18900; check validation 4050; check test 4050
for f in train.csv validation.csv test.csv classes.json sample_submission.csv; do
  [[ -f "$DATA/$f" ]] || { echo "FAIL: missing $f"; exit 1; }
done
echo "OK: data ready at $DATA"
