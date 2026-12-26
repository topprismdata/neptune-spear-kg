#!/bin/bash
# neptune-spear-kg morning settle — 2026-12-21 (run manually or via cron notification)
set -u
KG="$(cd "$(dirname "$0")/.." && pwd)"
LOG="$KG/benchmarks/manifold/morning_settle_$(date +%Y%m%d_%H%M).log"
exec > >(tee "$LOG") 2>&1
echo "=== daily settle started $(date '+%F %T') ==="
PY=~/.pyenv/versions/3.10.14/bin/python3
echo "=== 1/3 Metaculus bot dry-run (46720 Doomsday resolves 12/21) ==="
$PY "$KG/benchmarks/metaculus/onso_metaculus_bot.py" 2>&1 | tail -30

echo "=== 2/3 Manifold paper trader score (Dune resolves 12/21) ==="
$PY "$KG/benchmarks/manifold/onso_manifold_paper_trader.py" --score 2>&1 | tail -25

echo "=== 3/3 FRI / CLEF / TEST-SET release check (Gmail, inbox+spam) ==="
osascript -e 'tell application "Google Chrome" to open location "https://mail.google.com/mail/u/0/#search/forecastbench+OR+forecastingresearch+OR+clef+OR+codabench+OR+semeval+OR+%22test+set%22+OR+%22test+data%22"' >/dev/null 2>&1 && echo "Gmail search opened in Chrome — look for: FRI bucket reply, CLEF 2027 confirmation, SemEval Task 9 approvals, **Task 9 ST1 test-set release (evaluation phase opens 1/12 14:00 UTC)**, AgentRisk updates."
osascript -e 'display notification "晨间结算完成 — 查看 Chrome 里的 Gmail 搜索结果（test 集发布邮件?）" with title "neptune-spear-kg settle" sound name "Glass"' >/dev/null 2>&1
echo "=== DONE — record outcomes in HANDOFF.md ==="
