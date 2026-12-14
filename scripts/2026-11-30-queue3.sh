#!/bin/bash
# Finishes the follow-up tests (2026-12-01): rule-only stages, full-data inversion, full-data pair-rate gate. Resume-safe; each stage retried up to 3 times
# (a stage once died with a segmentation fault at start-up). At the end it archives the results and pushes them.
cd "$(dirname "$0")/.."
for s in rule_gate rule_fp rule_baselines rule_ablation inv_full pair_full; do
  for try in 1 2 3; do
    echo "=== $(date '+%H:%M:%S') stage $s try $try"
    .venv/bin/python scripts/2026-11-30-new-tests.py $s > results/newtests_$s.log 2>&1 && break
    echo "stage $s try $try FAILED"
  done
done
.venv/bin/python scripts/export_results.py export
git add results_archive && git commit -q -m "Results archive after the remaining follow-up runs

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" && git push -q origin feat/new-splits
echo "=== $(date '+%H:%M:%S') queue3 done"
