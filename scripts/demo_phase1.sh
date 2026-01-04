#!/usr/bin/env bash
set -euo pipefail

DATA_DIR=${1:-data/tiny}
TRAIN_TEMPLATE="configs/example_tiny.template.yaml"
EVAL_TEMPLATE="configs/example_tiny_eval.template.yaml"
TRAIN_CONFIG="configs/example_tiny.yaml"
EVAL_CONFIG="configs/example_tiny_eval.yaml"

printf "[demo] Creating tiny dataset at %s...\n" "$DATA_DIR"
python scripts/make_tiny_image_dataset.py --out "$DATA_DIR"

printf "[demo] Registering dataset...\n"
OUTPUT=$(rlrs dataset add --name tiny --path "$DATA_DIR" --version v1)
printf "%s\n" "$OUTPUT"

DATASET_VERSION_ID=$(printf "%s\n" "$OUTPUT" | awk -F': ' '/Dataset version id:/ {print $2}')
if [ -z "${DATASET_VERSION_ID}" ]; then
  echo "[demo] Failed to read dataset_version_id from output." >&2
  exit 1
fi
export DATASET_VERSION_ID

printf "[demo] Preparing configs...\n"
cp "$TRAIN_TEMPLATE" "$TRAIN_CONFIG"
cp "$EVAL_TEMPLATE" "$EVAL_CONFIG"

python - <<'PY'
from pathlib import Path
import os

version_id = os.environ.get("DATASET_VERSION_ID")
if not version_id:
    raise SystemExit("Missing dataset version id")

for path in ("configs/example_tiny.yaml", "configs/example_tiny_eval.yaml"):
    data = Path(path).read_text()
    Path(path).write_text(data.replace("<PASTE_DATASET_VERSION_ID_HERE>", version_id))
PY

printf "[demo] Training...\n"
rlrs train --config "$TRAIN_CONFIG"

printf "[demo] Evaluating...\n"
rlrs eval --config "$EVAL_CONFIG"

printf "[demo] Done. Report at outputs/tiny_run/report.html\n"
