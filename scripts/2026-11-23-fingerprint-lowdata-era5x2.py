"""Offline check: on era 5x2, do the fingerprints still find each hospital's twin when hospitals hold little data?

No model training. For each data fraction, every hospital keeps that fraction of its train (and validation) patients
(``regimes.subsample_frame``, as in notebook 18), each fingerprint is computed from the TRAIN rows that remain, and we ask:
  twin_top1       share of hospitals whose nearest neighbour is their twin (chance 1/9 = 0.11)
  twin_over_other twin distance / mean distance to the 8 non-twins, on a symmetrised D (below 1 = twin is closer)
  twin_weight     mean aggregation weight on the twin at T=0.5 (oracle = 0.5, chance 0.11)
Mean and worst case over seeds 42-46 and 3 subsample draws each.
Run: ARMD_DIR=... python scripts/2026-11-23-fingerprint-lowdata-era5x2.py [cached_df.pkl]
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from amr_fed.data_loader import PK, load_cohort_frame  # noqa: E402
from amr_fed.federated.regimes import subsample_frame  # noqa: E402
from amr_fed.label_fingerprints import CANDIDATES, weights_from_dissimilarity  # noqa: E402
from amr_fed.partition import era_cluster_split  # noqa: E402
from amr_fed.topology import train_frame  # noqa: E402

FRACS = (1.0, 0.1, 0.03, 0.01, 0.003)
SEEDS, DRAWS, T, PER = (42, 43, 44, 45, 46), 3, 0.5, 2
VIEWS = ["topology_v3 (current)", "casemix JS (label-free)", "antibiotic rates", "antibiogram",
         "cross-antibiogram loss"]


def metrics(D, twin):
    n = len(D)
    Dm = np.array(D, float)
    np.fill_diagonal(Dm, np.inf)
    top1 = float(np.mean([twin[i] == int(np.argmin(Dm[i])) for i in range(n)]))
    S = (np.array(D, float) + np.array(D, float).T) / 2
    np.fill_diagonal(S, np.nan)
    ratio = float(np.mean([S[i, twin[i]] / np.nanmean(np.delete(S[i], [i, twin[i]])) for i in range(n)]))
    tw = float(np.mean([weights_from_dissimilarity(D, T)[i, twin[i]] for i in range(n)]))
    return top1, ratio, tw


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else None
    df = pd.read_pickle(cache) if cache else load_cohort_frame()
    rows = []
    for seed in SEEDS:
        raw = era_cluster_split(df, n_clients=10, n_eras=5, seed=seed)
        codes, uniques = pd.factorize(raw)
        assign = pd.Series(codes, index=raw.index)
        era = np.array([int(u) // PER for u in uniques])
        n = len(uniques)
        twin = np.array([int(np.where((era == era[i]) & (np.arange(n) != i))[0][0]) for i in range(n)])
        hosp = [df[df[PK].map(assign) == c] for c in range(n)]
        for frac in FRACS:
            for draw in range(1 if frac == 1.0 else DRAWS):
                frames = []
                for c in range(n):
                    if frac == 1.0:
                        frames.append(train_frame(hosp[c], seed))
                    else:   # keep ONLY the train patients that subsample_frame kept (its returned split codes)
                        sub, code = subsample_frame(hosp[c], seed, c + 100 * draw, frac)
                        frames.append(sub[sub[PK].map(code) == 0])
                n_pat = int(np.median([f[PK].nunique() for f in frames]))
                n_rows = int(np.median([len(f) for f in frames]))
                for v in VIEWS:
                    t1, ratio, tw = metrics(np.asarray(CANDIDATES[v](frames), float), twin)
                    rows.append(dict(seed=seed, frac=frac, draw=draw, view=v, train_patients=n_pat, train_rows=n_rows,
                                     twin_top1=t1, twin_over_other=ratio, twin_weight=tw))
        print(f"seed {seed} done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results" / "fingerprint_lowdata_era5x2.csv", index=False)
    pd.set_option("display.width", 220)
    g = r.groupby(["frac", "view"], sort=False)
    out = g.agg(train_patients=("train_patients", "median"), train_rows=("train_rows", "median"),
                top1_mean=("twin_top1", "mean"), top1_worst=("twin_top1", "min"),
                twin_over_other=("twin_over_other", "mean"), twin_weight=("twin_weight", "mean")).round(2)
    print(out.to_string())


if __name__ == "__main__":
    main()
