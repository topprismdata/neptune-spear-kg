#!/usr/bin/env bash
# AgentRisk (SemEval 2027 Task 10) — one-command test-day driver.
#
# Usage:
#   bash run_agentrisk_test.sh --drop <official-test-drop.jsonl> \
#        [--policy policy/policy_illustrative_v1.json] [--backend omp-flash] \
#        [--pack-only]
#
# Steps (order matters; drv consumes stage1 ensemble, never gold):
#   1  ingest official unlabeled test drop -> data/test.jsonl (id-set checked)
#   2  test_round.py freeze  +  plan --split test        (pre-flight checklist)
#   3  run_dev_via_omp.py --split test --steps all       (zs/fs/fshi/stage1/drv/final)
#   4  test_round.py validate --split test --emit        (coverage + schema gates)
#   5  submission_pack.py make for s1/s2a/s2b/s3 -> predictions.jsonl + ZIP
#   6  print upload map: s1=18508, s2a=18509, s2b=18510, s3=18674
#
# --pack-only skips 1-4 and just packs whatever results/ensemble_test.json exists
# (for rehearsal / re-pack after a validate failure).
set -u
cd "$(dirname "$0")"
PY="${PY:-python3}"
DROP=""
POLICY="policy/policy_illustrative_v1.json"
BACKEND="omp-flash"
PACK_ONLY=0
OUT_DIR="results/test_submission_$(date +%Y%m%d)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --drop) DROP="$2"; shift 2;;
    --policy) POLICY="$2"; shift 2;;
    --backend) BACKEND="$2"; shift 2;;
    --pack-only) PACK_ONLY=1; shift;;
    --out-dir) OUT_DIR="$2"; shift 2;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
mkdir -p "$OUT_DIR"

if [[ $PACK_ONLY != 1 ]]; then
  [[ -f "$DROP" ]] || { echo "ERROR: --drop <official-test-drop.jsonl> missing"; exit 2; }
  echo "=== 1/5 ingest official test drop ==="
  "$PY" submission_pack.py ingest --src "$DROP" --out data/test.jsonl || exit 1
  echo "=== 2/5 freeze + plan ==="
  "$PY" test_round.py freeze || exit 1
  "$PY" test_round.py plan --split test | tail -8 || exit 1
  echo "=== 3/5 inference (zs/fs/fshi/stage1/drv/final) ==="
  "$PY" run_dev_via_omp.py --split test --steps all || exit 1
  echo "=== 4/5 validate --emit ==="
  "$PY" test_round.py validate --split test --backend "$BACKEND" --emit || exit 1
fi

echo "=== 5/5 pack official submissions ==="
[[ -f results/ensemble_test.json ]] || { echo "ERROR: results/ensemble_test.json missing"; exit 1; }
[[ -f data/test.jsonl ]] || { echo "ERROR: data/test.jsonl missing"; exit 1; }
FAIL=0
for T in s1 s2a s2b s3; do
  EXTRA=""
  [[ "$T" == s3 ]] && EXTRA="--policy $POLICY"
  echo "--- pack $T ---"
  "$PY" submission_pack.py make --task "$T" \
      --ensemble results/ensemble_test.json --against data/test.jsonl \
      --out "$OUT_DIR/predictions_${T}.jsonl" --zip "$OUT_DIR/submission_${T}.zip" $EXTRA || FAIL=1
done
echo "=== upload map (Codabench, logged in as onso-research) ==="
echo "  ST1 18508 <- $OUT_DIR/submission_s1.zip"
echo "  ST2a 18509 <- $OUT_DIR/submission_s2a.zip"
echo "  ST2b 18510 <- $OUT_DIR/submission_s2b.zip"
echo "  ST3 18674 <- $OUT_DIR/submission_s3.zip (policy: $POLICY)"
echo "=== driver done, FAIL=$FAIL ==="
exit $FAIL
