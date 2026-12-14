"""Offline test on the era 5x2 split: which fingerprint finds the twin hospitals and predicts transfer?

Ground truth = SimFT cross-evaluation losses saved by notebook 23 (results/amr_era5x2.json):
G[i, j] = loss of hospital j's model on hospital i's rows minus i's own model's loss (transfer_gap).
Twin truth = the era each hospital came from (hospitals 2k and 2k+1 of era_cluster_split(n_eras=5)).

Reports, per fingerprint and for a learned multi-view combination (ridge on standardised distances,
leave-one-seed-out so the held-out seed never trains the weights):
  spearman      pooled Spearman of the dissimilarity with G (higher = better)
  row_spearman  mean per-hospital Spearman (does D rank MY neighbours right? the one aggregation weights use)
  twin_top1     share of hospitals whose nearest neighbour is their twin (chance 1/9)
  twin_weight   mean aggregation weight on the twin at T=0.5, the temperature v3 used (oracle = 0.5, chance 0.11)
Run: ARMD_DIR=... python scripts/2026-11-23-fingerprint-offline-era5x2.py [cached_df.pkl]
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from amr_fed.data_loader import PK, load_cohort_frame  # noqa: E402
from amr_fed.label_fingerprints import (CANDIDATES, _spearman, score_against,  # noqa: E402
                                        transfer_gap, weights_from_dissimilarity)
from amr_fed.partition import era_cluster_split  # noqa: E402
from amr_fed.topology import train_frame  # noqa: E402

N_ERAS, PER, T = 5, 2, 0.5
VIEWS = ["topology_v3 (current)", "casemix JS (label-free)", "antibiotic rates", "antibiogram",
         "cross-antibiogram loss"]


def twin_metrics(D, twin, T=T):
    n = len(D)
    Dm = np.array(D, float)
    np.fill_diagonal(Dm, np.inf)
    top1 = float(np.mean([twin[i] == int(np.argmin(Dm[i])) for i in range(n)]))
    W = weights_from_dissimilarity(D, T)
    tw = float(np.mean([W[i, twin[i]] for i in range(n)]))
    return top1, tw


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else None
    df = pd.read_pickle(cache) if cache else load_cohort_frame()
    res = json.load(open(ROOT / "results" / "amr_era5x2.json"))["simft"]
    per_seed = {}
    for seed, run in zip(res["seeds"], res["runs"]):
        raw = era_cluster_split(df, n_clients=N_ERAS * PER, n_eras=N_ERAS, seed=seed)
        codes, uniques = pd.factorize(raw)
        assign = pd.Series(codes, index=raw.index)
        n = len(uniques)
        era = np.array([int(u) // PER for u in uniques])
        twin = np.array([int(np.where((era == era[i]) & (np.arange(n) != i))[0][0]) for i in range(n)])
        sizes = [int((assign == c).sum()) for c in range(n)]
        assert sizes == run["sizes"], f"seed {seed}: rebuilt sizes differ from the Colab run"
        frames = [train_frame(df[df[PK].map(assign) == c], seed) for c in range(n)]
        G = np.mean([transfer_gap(r["L"]) for r in run["simft_rounds"]], axis=0)
        Ds = {name: np.asarray(CANDIDATES[name](frames), float) for name in VIEWS}
        same = (era[:, None] == era[None, :]) & ~np.eye(n, dtype=bool)
        off = ~np.eye(n, dtype=bool)
        print(f"seed {seed}: mean transfer gap to twin {G[same].mean():.4f} vs other eras {G[off & ~same].mean():.4f}")
        per_seed[seed] = dict(G=G, Ds=Ds, twin=twin, off=off, same=same)

    def z(x):
        return (x - x.mean()) / (x.std() + 1e-12)

    def stack(s):
        d = per_seed[s]
        return np.column_stack([z(d["Ds"][v][d["off"]]) for v in VIEWS]), z(d["G"][d["off"]])

    rows = []
    seeds = list(per_seed)
    for s in seeds:
        d = per_seed[s]
        n = len(d["twin"])
        for v in VIEWS:
            sp = score_against(d["Ds"][v], d["G"], n_perm=200, seed=s)
            t1, tw = twin_metrics(d["Ds"][v], d["twin"])
            rows.append(dict(seed=s, method=v, spearman=sp["pooled"], row_spearman=sp["row"], twin_top1=t1, twin_weight=tw))
            for Tt in (0.2, 0.1, 0.05):
                rows.append(dict(seed=s, method=f"{v} @T={Tt}", twin_weight=twin_metrics(d["Ds"][v], d["twin"], Tt)[1]))
        # learned combination, trained on the OTHER seeds
        Xtr = np.vstack([stack(o)[0] for o in seeds if o != s])
        ytr = np.concatenate([stack(o)[1] for o in seeds if o != s])
        lam = 1.0
        coef = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1]), Xtr.T @ ytr)
        Dc = np.zeros((n, n))
        Dc[d["off"]] = np.column_stack([z(d["Ds"][v][d["off"]]) for v in VIEWS]) @ coef
        sp = score_against(Dc, d["G"], n_perm=200, seed=s)
        t1, tw = twin_metrics(Dc, d["twin"])
        rows.append(dict(seed=s, method="LEARNED combination", spearman=sp["pooled"], row_spearman=sp["row"], twin_top1=t1, twin_weight=tw))
        rows.append(dict(seed=s, method="(coef: " + ", ".join(f"{c:+.2f}" for c in coef) + ")",
                         spearman=np.nan, twin_top1=np.nan, twin_weight=np.nan))
        Dt = np.where(d["same"], 0.0, 1.0)
        t1, tw = twin_metrics(Dt, d["twin"])
        spt = score_against(Dt, d["G"], n_perm=50, seed=s)
        rows.append(dict(seed=s, method="TRUE twins (ceiling)", spearman=spt["pooled"], row_spearman=spt["row"],
                         twin_top1=t1, twin_weight=tw))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "fingerprint_offline_era5x2.csv", index=False)
    summ = out[~out.method.str.startswith("(coef")].groupby("method", sort=False)[
        ["spearman", "twin_top1", "twin_weight"]].mean().round(3)
    pd.set_option("display.width", 200)
    print(summ.to_string())
    print(out[out.method.str.startswith("(coef")].to_string(index=False))
    print("view order:", VIEWS)


if __name__ == "__main__":
    main()
