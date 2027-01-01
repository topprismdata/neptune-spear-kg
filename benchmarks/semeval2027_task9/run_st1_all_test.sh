#!/usr/bin/env bash
# Task 9 ST1 — all-language test submission driver (rehearsal & test day).
#
# Usage:
#   bash run_st1_all_test.sh --data-root <dir-with-<LANG>/subtask-1-participant.txt> \
#        [--ru-root <dir-containing-RU/>] [--out-dir results/test_submission_YYYYMMDD] \
#        [--langs EN BG PT RU] [--skip-inference] [--no-llm]
#
# --with-llm (DEFAULT ON): for PT and RU also run llm_zeroshot_test.py and fuse
#   by union (dev LB 2027-01-01: PT ens3 0.6038 -> union 0.6550; RU ens3 0.6061
#   -> union 0.6348). EN: union hurt on dev (0.4210 < ens3 0.4327) -> NOT fused;
#   BG: val fusion negative -> never fused. Pass --no-llm to skip LLM calls.
#
# Default --data-root points at the dev releases (rehearsal). On test day pass the
# official test release dir with the same per-language layout. For each language:
#   1. probe offset convention (recover vs raw)
#   2. generate submission with the device-LB-verified config per language
#      (EN ens3{m, m_d, m_d3}@0.45 · BG single d3@0.55 · PT ens3{m, m_d2, m_d3}@0.60 ·
#       RU ens3{m_d, m_d2, m_d3}@0.55 — dev LB: 0.4327 / 0.5457 / 0.6038 / 0.6061;
#       ensembles beat singles on EN/PT/RU, hurt BG (0.5154 < 0.5457) so BG stays single.
#       PT/RU add LLM zero-shot union -> dev LB 0.6550 / 0.6348)
#   3. validate the output format
# Skips a language whose participant file is missing (e.g. not yet released).
set -u
cd "$(dirname "$0")"
PY="${PY:-$HOME/.pyenv/versions/3.10.14/bin/python3}"
DATA_ROOT="data/full-data/3_dev-set-nov-release"
RU_ROOT="data/full-data/5_dev-russian-release"
OUT_DIR="results/rehearsal_submission"
LANGS="EN BG PT RU"
WITH_LLM=1
declare -A MODEL=(
  [EN]="results/xlmr_multi,results/xlmr_multi_distill,results/xlmr_multi_distill3"
  [BG]="results/xlmr_multi_distill3"
  [PT]="results/xlmr_multi,results/xlmr_multi_distill2,results/xlmr_multi_distill3"
  [RU]="results/xlmr_multi_distill,results/xlmr_multi_distill2,results/xlmr_multi_distill3"
)
declare -A THRESH=( [EN]=0.45 [BG]=0.55 [PT]=0.60 [RU]=0.55 )

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-root) DATA_ROOT="$2"; shift 2;;
    --ru-root) RU_ROOT="$2"; shift 2;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    --langs) LANGS="$2"; shift 2;;
    --skip-inference) SKIP=1; shift;;
    --with-llm) WITH_LLM=1; shift;;
    --no-llm) WITH_LLM=0; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
mkdir -p "$OUT_DIR"
declare -A LANG_DIR=( [EN]="$DATA_ROOT/EN" [BG]="$DATA_ROOT/BG" [PT]="$DATA_ROOT/PT" [RU]="$RU_ROOT/RU" )
FAIL=0
for L in $LANGS; do
  DIR="${LANG_DIR[$L]}"
  PART="$DIR/subtask-1-participant.txt"
  RAW="$DIR/raw-documents"
  if [[ ! -f "$PART" ]]; then
    echo "[$L] SKIP (no participant file at $PART)"
    continue
  fi
  echo "=== [$L] $(date '+%T') probe ==="
  if ! OUT=$("$PY" probe_offset_convention.py --participant "$PART" --raw-dir "$RAW"); then
    echo "[$L] offset probe failed (rc=$?): $OUT"; FAIL=1; continue
  fi
  echo "$OUT"
  EXTRA=""
  echo "$OUT" | grep -q "RECOMMEND: RAW" && EXTRA="--no-recover"
  OUT_FILE="$OUT_DIR/submission_ST1_${L}.tsv"
  LLM_EXTRA=""
  if [[ "${WITH_LLM:-0}" == 1 && ( "$L" == "PT" || "$L" == "RU" ) && "${SKIP:-0}" != 1 ]]; then
    LLM_CKPT="$OUT_DIR/llm_zeroshot_test_${L}.json"
    echo "=== [$L] LLM zero-shot (fusion input) ==="
    "$PY" llm_zeroshot_test.py --lang "$L" --test-file "$PART" --raw-dir "$RAW" \
        --out "$LLM_CKPT" $EXTRA || { echo "[$L] LLM step failed"; FAIL=1; continue; }
    LLM_EXTRA="--llm-preds $LLM_CKPT"
  fi
  if [[ "${SKIP:-0}" != 1 ]]; then
    echo "=== [$L] generate ==="
    "$PY" submit_st1_test.py --lang "$L" --model-dir "${MODEL[$L]}" --threshold "${THRESH[$L]}" \
        --test-file "$PART" --raw-dir "$RAW" --out "$OUT_FILE" $EXTRA $LLM_EXTRA || { FAIL=1; continue; }
  else
    echo "[$L] skip inference (validating existing $OUT_FILE)"
    [[ -f "$OUT_FILE" ]] || { echo "[$L] missing output, cannot validate"; FAIL=1; continue; }
  fi
  echo "=== [$L] validate ==="
  "$PY" validate_st1_submission.py --submission "$OUT_FILE" \
      --participant "$PART" --raw-dir "$RAW" || FAIL=1
done
echo "=== driver done, FAIL=$FAIL ==="
exit $FAIL
