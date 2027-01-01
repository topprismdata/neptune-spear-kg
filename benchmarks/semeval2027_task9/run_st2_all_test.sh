#!/usr/bin/env bash
# SemEval 2027 Task 9 Subtask 2 (Framing in Images, EN) test-day driver.
#
# Runs the dev-LB-winning VLM ensembles on an official participant drop and
# writes the submission zip (inner file `subtask_2_best_prediction.txt`):
#   2a: vote>=2 {v1-high, v2-default, v2-high} + few-shot v4c fill  (dev LB 0.4960, sub 4507)
#   2b: vote>=2 {v2-default, v2-text-ctx, v4c-text-ctx} + v2-text-ctx fill (dev LB 0.6364, sub 4511)
#
# Usage:
#   bash run_st2_all_test.sh --data-root <dir> --variant 2a --out-dir results/test_2a
#   bash run_st2_all_test.sh --data-root <dir> --variant 2b --out-dir results/test_2b
#
# <data-root> must contain:
#   subtask-<variant>-participant.txt
#   raw-documents/                (images + article .txt)
#   subtask-1-annotations-for-subtask-2b-participant.txt   (2b only; gold text frames)
#
# Rehearsal on the dev release (reuses the ds-flash dev checkpoints, no API calls):
#   bash run_st2_all_test.sh --data-root data/full-data/3_dev-set-nov-release/EN \
#        --variant 2a --tag ds-flash --out-dir results/rehearsal_2a
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PY:-$HOME/.pyenv/versions/3.10.14/bin/python3}"
DATA_ROOT=""
VARIANT=""
OUT_DIR=""
TAG="test"
CONCURRENCY=3

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --concurrency) CONCURRENCY="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$DATA_ROOT" && -n "$VARIANT" ]] || { echo "usage: $0 --data-root <dir> --variant 2a|2b [--out-dir <dir>] [--tag test] [--concurrency 3]" >&2; exit 2; }
[[ "$VARIANT" == "2a" || "$VARIANT" == "2b" ]] || { echo "--variant must be 2a or 2b" >&2; exit 2; }
[[ -d "$DATA_ROOT" ]] || { echo "data root not found: $DATA_ROOT" >&2; exit 2; }
OUT_DIR="${OUT_DIR:-$HERE/results/test_${VARIANT}}"
mkdir -p "$OUT_DIR"

PART="$DATA_ROOT/subtask-${VARIANT}-participant.txt"
[[ -f "$PART" ]] || { echo "participant file not found: $PART" >&2; exit 2; }
[[ -d "$DATA_ROOT/raw-documents" ]] || { echo "raw-documents/ not found under $DATA_ROOT" >&2; exit 2; }
if [[ "$VARIANT" == "2b" && ! -f "$DATA_ROOT/subtask-1-annotations-for-subtask-2b-participant.txt" ]]; then
  echo "2b requires subtask-1-annotations-for-subtask-2b-participant.txt under $DATA_ROOT" >&2; exit 2
fi

cd "$HERE"
R="results"
ZS="llm_st2_zeroshot_${TAG}"
FS="llm_st2_zeroshot_${TAG}"

run_zs() {  # run_zs <variant v1|v2> <effort|default> [extra args...]
  local variant="$1" effort="$2"; shift 2
  local eflag=()
  [[ "$effort" != "default" ]] && eflag=(--effort "$effort")
  "$PY" llm_st2_zeroshot.py --dev "$VARIANT" --dev-root "$DATA_ROOT" --tag "$TAG" \
      --variant "$variant" --concurrency "$CONCURRENCY" "${eflag[@]}" "$@"
}
run_fs() {  # run_fs <variant v3fs|v4a|v4b|v4c> <effort> [extra args...]
  local variant="$1" effort="$2"; shift 2
  local eflag=()
  [[ "$effort" != "default" ]] && eflag=(--effort "$effort")
  "$PY" llm_st2_fewshot.py --dev "$VARIANT" --dev-root "$DATA_ROOT" --tag "$TAG" \
      --variant "$variant" --concurrency "$CONCURRENCY" "${eflag[@]}" "$@"
}

if [[ "$VARIANT" == "2a" ]]; then
  run_zs v1 high
  run_zs v2 default
  run_zs v2 high
  run_fs v4c high
  VOTERS=( "$R/${ZS}_effort-high_dev2a.json" \
           "$R/${ZS}_v2_effort-default_dev2a.json" \
           "$R/${ZS}_v2_effort-high_dev2a.json" )
  FILL="$R/${FS}_v4c_effort-high_dev2a.json"
else
  run_zs v2 default
  run_zs v2 high --text-ctx
  run_fs v4c high --text-ctx
  VOTERS=( "$R/${ZS}_v2_effort-default_dev2b.json" \
           "$R/${ZS}_v2tc_effort-high_dev2b.json" \
           "$R/${FS}_v4ctc_effort-high_dev2b.json" )
  FILL="$R/${ZS}_v2tc_effort-high_dev2b.json"
fi

for f in "${VOTERS[@]}" "$FILL"; do
  [[ -f "$f" ]] || { echo "missing checkpoint: $f" >&2; exit 1; }
done

PREDS="$OUT_DIR/preds_st2${VARIANT}.json"
"$PY" assemble_st2.py --voters "${VOTERS[@]}" --fill "$FILL" --need 2 --out "$PREDS"

TSV="$OUT_DIR/sub_st${VARIANT}.tsv"
ZIP="$OUT_DIR/sub_st${VARIANT}.zip"
"$PY" submit_st2_test.py --predictions "$PREDS" --participant "$PART" --out "$TSV" --zip "$ZIP"

echo "[run_st2_all_test] DONE variant=${VARIANT} tag=${TAG} -> $ZIP"
echo "[run_st2_all_test] submit: $PY submit_codabench_api.py --competition $([[ $VARIANT == 2a ]] && echo 8 || echo 12) --zip $ZIP"
