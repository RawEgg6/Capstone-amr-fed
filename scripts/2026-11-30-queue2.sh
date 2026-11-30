#!/bin/bash
# Re-runs the rule-only stages after the first queue (the first rule_gate attempt died with a segmentation fault at start-up; runs are resume-safe).
cd "$(dirname "$0")/.."
while pgrep -f "2026-11-30-queue.sh" >/dev/null; do sleep 30; done
for s in rule_gate rule_fp rule_baselines rule_ablation; do
  for try in 1 2 3; do
    echo "=== $(date '+%H:%M:%S') stage $s try $try"
    python scripts/2026-11-30-new-tests.py $s > results/newtests_$s.log 2>&1 && break
    echo "stage $s try $try FAILED"
  done
done
echo "=== $(date '+%H:%M:%S') queue2 done"
