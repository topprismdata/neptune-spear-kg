#!/bin/bash
# neptune-spear-kg morning settle — 2026-12-21 (run manually or via cron notification)
set -u
KG=/Users/ghb/neptune-spear-kg
PY=~/.pyenv/versions/3.10.14/bin/python3
echo "=== 1/3 Metaculus 46720 (Doomsday, resolves 12/21) ==="
$PY "$KG/benchmarks/metaculus/trade_metaculus_v3.py" --check 2>&1 | tail -15 || echo "check cmd differs — see benchmarks/metaculus/ for entry point"

echo "=== 2/3 Manifold paper trader score (Dune resolves 12/21) ==="
$PY "$KG/benchmarks/manifold/paper_trade_v1.py" --score 2>&1 | tail -25

echo "=== 3/3 FRI reply check (Gmail, inbox+spam) ==="
osascript -e 'tell application "Google Chrome" to open location "https://mail.google.com/mail/u/0/#search/forecastbench+OR+forecastingresearch"' >/dev/null 2>&1 && echo "Gmail search opened in Chrome — look for a reply from forecastbench/forecastingresearch (bucket provisioning)."
echo "=== DONE — then: update HANDOFF.md First Live Settlements with outcomes ==="
