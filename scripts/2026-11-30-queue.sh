#!/bin/bash
# Runs the follow-up tests one after another (they share one temp directory, so never in parallel). Needs ARMD_DIR. Resume-safe: re-run to continue.
cd "$(dirname "$0")/.."
for s in rule_gate rule_fp inv_baselines inv_ablation rule_baselines rule_ablation nat_org10 nat_louvain3 budget_org10 budget_louvain3 inv_full pair_full; do
  echo "=== $(date '+%H:%M:%S') stage $s"
  python scripts/2026-11-30-new-tests.py $s > results/newtests_$s.log 2>&1 || echo "stage $s FAILED (see results/newtests_$s.log)"
done
echo "=== $(date '+%H:%M:%S') queue done"
