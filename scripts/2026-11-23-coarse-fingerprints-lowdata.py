"""Offline: which fingerprint still finds each hospital's twin (era 5x2) when hospitals hold little data?

Coarse, label-free fingerprints (few numbers, so little data is enough): the mix of organisms, antibiotics
(the testing panel), specimen types, wards, age, sex, ordering mode and ADI, each as a distribution compared by
Jensen-Shannon divergence, plus averages of them. Compared with the existing fingerprints at the same data levels.
Data levels use ``regimes.subsample_frame`` and ONLY the train patients it kept (as in notebook 18).
Metrics (chance in brackets): twin_top1 [0.11], twin_over_other [1.0, below 1 = twin closer], twin_weight at T=0.5 [0.11].
Run: ARMD_DIR=... python scripts/2026-11-23-coarse-fingerprints-lowdata.py [cached_df.pkl]
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from amr_fed import config  # noqa: E402
from amr_fed.data_loader import PK, load_cohort_frame  # noqa: E402
from amr_fed.federated.regimes import subsample_frame  # noqa: E402
from amr_fed.label_fingerprints import CANDIDATES, weights_from_dissimilarity  # noqa: E402
from amr_fed.partition import _specimen_category, era_cluster_split  # noqa: E402
from amr_fed.topology import train_frame  # noqa: E402

C = config.COLUMNS
FRACS, SEEDS, DRAWS, T, PER = (1.0, 0.1, 0.03, 0.01, 0.003), (42, 43, 44, 45, 46), 3, 0.5, 2
COARSE = ["organism", "antibiotic", "specimen", "ward", "age", "gender", "ordering", "adi"]
COMBOS = {"combo: organism+antibiotic": ["organism", "antibiotic"],
          "combo: patient mix (age,sex,ward,adi)": ["age", "gender", "ward", "adi"],
          "combo: all coarse": COARSE}


def prepare(df):
    d = df[[PK, C["organism"], C["antibiotic"], C["age"], C["gender"], "ward", C["adi_score"],
            config.COLUMNS["culture_description"], "ordering_mode", "label"]].copy()
    d["specimen"] = _specimen_category(df[C["culture_description"]]).values
    adi = pd.to_numeric(d[C["adi_score"]], errors="coerce")
    d["adi"] = pd.qcut(adi.rank(method="first"), 5, labels=False).astype("float").fillna(-1).astype(int)
    return d.rename(columns={C["organism"]: "organism", C["antibiotic"]: "antibiotic", C["age"]: "age",
                             C["gender"]: "gender", "ordering_mode": "ordering"})


def dist_matrix(frames, col, cats):
    P = np.zeros((len(frames), len(cats)))
    idx = {c: i for i, c in enumerate(cats)}
    for h, f in enumerate(frames):
        v = f[col].astype(str).value_counts()
        for k, n in v.items():
            P[h, idx[k]] = n
    P = P + 0.5 / len(cats)                      # tiny smoothing so empty cells do not blow up the divergence
    P = P / P.sum(axis=1, keepdims=True)
    M = (P[:, None, :] + P[None, :, :]) / 2
    kl = lambda A, B: (A * np.log(A / B)).sum(-1)
    return (kl(P[:, None, :], M) + kl(P[None, :, :], M)) / 2


def zoff(D):
    off = ~np.eye(len(D), dtype=bool)
    out = np.zeros_like(D)
    out[off] = (D[off] - D[off].mean()) / (D[off].std() + 1e-12)
    return out


def metrics(D, twin):
    n = len(D)
    Dm = np.array(D, float)
    np.fill_diagonal(Dm, np.inf)
    top1 = float(np.mean([twin[i] == int(np.argmin(Dm[i])) for i in range(n)]))
    S = (np.array(D, float) + np.array(D, float).T) / 2
    np.fill_diagonal(S, np.nan)
    S = S - np.nanmin(S) + 1e-9                  # shift so combos built from z-scores give a sensible ratio
    ratio = float(np.mean([S[i, twin[i]] / np.nanmean(np.delete(S[i], [i, twin[i]])) for i in range(n)]))
    W = weights_from_dissimilarity(D, T)
    return top1, ratio, float(np.mean([W[i, twin[i]] for i in range(n)]))


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else None
    df = pd.read_pickle(cache) if cache else load_cohort_frame()
    d = prepare(df)
    cats = {c: sorted(d[c].astype(str).unique()) for c in COARSE}
    rows = []
    for seed in SEEDS:
        raw = era_cluster_split(df, n_clients=10, n_eras=5, seed=seed)
        codes, uniques = pd.factorize(raw)
        assign = pd.Series(codes, index=raw.index)
        era = np.array([int(u) // PER for u in uniques])
        n = len(uniques)
        twin = np.array([int(np.where((era == era[i]) & (np.arange(n) != i))[0][0]) for i in range(n)])
        hosp = [d[d[PK].map(assign) == c] for c in range(n)]
        for frac in FRACS:
            for draw in range(1 if frac == 1.0 else DRAWS):
                frames = []
                for c in range(n):
                    if frac == 1.0:
                        frames.append(train_frame(hosp[c], seed))
                    else:
                        sub, code = subsample_frame(hosp[c], seed, c + 100 * draw, frac)
                        frames.append(sub[sub[PK].map(code) == 0])
                pat = [f.drop_duplicates(PK) for f in frames]
                Ds = {}
                for col in COARSE:
                    use = pat if col in ("age", "gender", "ward", "adi") else frames
                    Ds[col] = dist_matrix(use, col, cats[col])
                Ds["existing: casemix JS (organism x antibiotic)"] = np.asarray(CANDIDATES["casemix JS (label-free)"](frames), float)
                for name, cols in COMBOS.items():
                    Ds[name] = np.mean([zoff(Ds[c]) for c in cols], axis=0)
                n_pat = int(np.median([f[PK].nunique() for f in frames]))
                for name, D in Ds.items():
                    t1, ratio, tw = metrics(D, twin)
                    rows.append(dict(seed=seed, frac=frac, draw=draw, fingerprint=name, train_patients=n_pat,
                                     twin_top1=t1, twin_over_other=ratio, twin_weight=tw))
        print(f"seed {seed} done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "results" / "coarse_fingerprints_lowdata.csv", index=False)
    pd.set_option("display.width", 220)
    piv = r.groupby(["fingerprint", "frac"])["twin_top1"].mean().unstack("frac").round(2)
    pat = r.groupby("frac")["train_patients"].median().astype(int).to_dict()
    print("train patients per hospital:", pat)
    print("\ntwin_top1 (mean over seeds and draws; chance 0.11)")
    print(piv.to_string())
    worst = r.groupby(["fingerprint", "frac"])["twin_top1"].min().unstack("frac").round(2)
    print("\ntwin_top1 WORST case")
    print(worst.to_string())
    print("\ntwin_weight at T=0.5 (oracle 0.5, chance 0.11)")
    print(r.groupby(["fingerprint", "frac"])["twin_weight"].mean().unstack("frac").round(2).to_string())


if __name__ == "__main__":
    main()
