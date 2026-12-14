"""Offline feature ablation of the topology fingerprint (no training): which features let a hospital put its weight on its TRUE group?

For each split (era-based inversion `shift25`, random-group rule-only `rule25`) and seed 42-46: build the ten hospitals, compute every
hospital's fingerprint from its TRAIN rows, then for each feature set compute the v3 weights (T = 0.5, same recipe as training) and report
the share of each hospital's weight that lands on its own group (the oracle puts 0.8 there; uniform weights put 0.4 plus the self weight's
share). Feature sets: the default; each feature dropped alone; each feature alone; and a label-free set (no homophily, history prior or
resistance rate: the statistics computed from labels). Needs ARMD_DIR.   python scripts/2026-11-30-fingerprint-ablation-offline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from amr_fed.data_loader import PK, load_cohort_frame  # noqa: E402
from amr_fed.federated import shift_runs as S  # noqa: E402
from amr_fed.topology import (DEFAULT_EXCLUDE, FEATURE_NAMES, SIZE_FEATURES, TopologyFingerprint, compute_fingerprint,  # noqa: E402
                              personalized_weights, select_features, train_frame, fingerprint_matrix)

SEEDS, T = (42, 43, 44, 45, 46), 0.5
LABEL_BASED = ("homophily_mean", "history_prior_rate", "resistance_rate")
BASE = DEFAULT_EXCLUDE + SIZE_FEATURES


def own_group_share(fps, groups, exclude):
    W = personalized_weights(fps, temperature=T, exclude=exclude)
    g = np.asarray(groups)
    eye = np.eye(len(g), dtype=bool)
    return float((W * ((g[:, None] == g[None, :]) & ~eye)).sum(1).mean()), W


def main():
    df0 = load_cohort_frame()
    rows, kept_log = [], []
    for exp in ("shift25", "rule25"):
        dfx, part = S.build(exp, df0)
        for seed in SEEDS:
            assign = part(dfx, seed)
            codes, uniques = pd.factorize(assign)
            groups = [S.era_group(u) for u in uniques]
            fps = []
            for c in range(len(uniques)):
                sub = dfx[dfx[PK].map(assign) == uniques[c]]
                fps.append(TopologyFingerprint(np.asarray(compute_fingerprint(train_frame(sub, seed)))))
            mat = fingerprint_matrix(fps)
            default_kept = select_features(mat, list(FEATURE_NAMES), exclude=BASE)[1]
            kept_log.append((exp, seed, default_kept))
            sets = {"default": BASE}
            for f in default_kept:
                sets[f"drop {f}"] = BASE + (f,)
                sets[f"only {f}"] = BASE + tuple(x for x in FEATURE_NAMES if x != f)
            sets["label-free (drop homophily, history prior)"] = BASE + LABEL_BASED
            for name, excl in sets.items():
                try:
                    share, _ = own_group_share(fps, groups, excl)
                except ValueError:
                    share = float("nan")
                rows.append({"split": exp, "seed": seed, "set": name, "own_group_share": share})
            print(exp, seed, "kept:", default_kept, flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "fingerprint_ablation_offline.csv", index=False)
    tab = out.pivot_table(index="set", columns="split", values="own_group_share", aggfunc="mean")
    print("\nmean share of weight on the own group (oracle 0.80; equal weights over the 9 others would give 0.44):")
    print(tab.round(3).sort_values("shift25", ascending=False).to_string())
    for exp, seed, k in kept_log:
        print(exp, seed, len(k), k)


if __name__ == "__main__":
    main()
