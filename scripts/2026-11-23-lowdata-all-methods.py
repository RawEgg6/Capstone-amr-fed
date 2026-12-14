"""Low-data comparison of every method on several splits (local CPU run, resume-safe).

Splits: era 5x2 (has an oracle), organism 10, ward-mixture 10 (the slide-136 split), Louvain 3.
Data levels: each hospital keeps 10% and 3% of its train/validation patients (same test patients).
Arms: FedAvg (+ local-only 40 epochs), v3_topo, v3_ab, v3_ab_shuffled, simft, oracle (era only); every personalized
arm ends with the same 8-epoch fine-tune. Seeds 42-44, 8 rounds x 4 local epochs, hidden 128 (as notebook 24).
Results: results/amr_lowdata_all_<split>_f<pct>.json (re-run to resume). Report: python <this file> report
Run: ARMD_DIR=... python scripts/2026-11-23-lowdata-all-methods.py [run [era5x2,org10 [0.01,0.003]]]
(1% and 0.3% were added afterwards for era5x2 and org10 only; hospitals keep at least 2 train patients.)
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from amr_fed.federated import budget_runs as BR  # noqa: E402
from amr_fed.federated import final_protocol as P  # noqa: E402
from amr_fed.federated.analysis import _fmt_stat, _stat  # noqa: E402
from amr_fed.partition import era_cluster_split, louvain_split, organism_community  # noqa: E402

SEEDS, FRACS = (42, 43, 44), (0.1, 0.03, 0.01, 0.003)
SPLITS = {   # name -> (partition_fn or None for the ward mixture, n_clients, arms)
    "era5x2": (lambda d, s: era_cluster_split(d, n_clients=10, n_eras=5, seed=s), 10,
               ("fedavg", "v3_topo", "v3_ab", "v3_ab_shuffled", "simft", "oracle")),
    "org10": (lambda d, s: organism_community(d, n_clients=10, seed=s), 10,
              ("fedavg", "v3_topo", "v3_ab", "v3_ab_shuffled", "simft")),
    "ward10": (None, 10, ("fedavg", "v3_topo", "v3_ab", "v3_ab_shuffled", "simft")),
    "louvain3": (lambda d, s: louvain_split(d, 3, s), 3,
                 ("fedavg", "v3_topo", "v3_ab", "v3_ab_shuffled", "simft")),
}
RES = ROOT / "results"


def path(split, frac):
    pct = frac * 100   # whole percents keep their old names (f010, f003); 0.3% becomes f003m (per-mille) so it cannot clash with 3%
    tag = f"f{int(round(pct)):03d}" if abs(pct - round(pct)) < 1e-9 else f"f{int(round(frac * 1000)):03d}m"
    return RES / f"amr_lowdata_all_{split}_{tag}.json"


def run(splits=None, fracs=None):
    import ray
    from amr_fed.data_loader import load_cohort_frame
    df = load_cohort_frame()
    RES.mkdir(exist_ok=True)
    for split, (fn, n, arm_keys) in SPLITS.items():
        if splits and split not in splits:
            continue
        arms = {k: dict(BR.PART_B_ARMS[k]) for k in arm_keys}
        if "oracle" in arms:
            arms["oracle"]["personalized_group_of"] = lambda raw: int(raw) // 2
        for frac in (fracs or FRACS):
            p = path(split, frac)
            res = json.load(open(p)) if p.exists() else {}
            kw = dict(seeds=SEEDS, df=df, rounds=8, local_epochs=BR.LOCAL_EPOCHS, local_only_epochs=40, hidden=128,
                      n_clients=n, train_frac=frac, **({"partition_fn": fn} if fn else {}))
            for key in arms:   # one arm at a time so a failing arm is logged and the rest still run
                if key == "simft" and frac < 0.005:
                    print(f"SKIP {split} {frac} simft: its validation half-split has nothing to select on at this size", flush=True)
                    continue
                try:
                    res = BR.run_part(res, arms, prefix=f"{split}/{frac}", kw=kw, run_arms=[key],
                                      checkpoint=lambda r, p=p: P.save_json(r, p), ray_shutdown=ray.shutdown)
                except Exception as e:  # noqa: BLE001
                    print(f"FAILED {split} {frac} {key}: {type(e).__name__}: {e}", flush=True)
            P.save_json(res, p)
            print(f"DONE {split} {frac}", flush=True)


def auroc(run):
    x = run["finetune"]["auroc"]
    return float(np.mean(x)) if isinstance(x, list) else float(x)


def report():
    for split in SPLITS:
        for frac in FRACS:
            p = path(split, frac)
            if not p.exists():
                continue
            res = json.load(open(p))
            if "fedavg" not in res:
                continue
            print(f"######## {split}, {frac * 100:g}% of each hospital's data ########")
            v = BR.part_b_values(res, "mean")
            for k, x in v.items():
                print(f"  {k:<22}{x.mean():.4f} +/- {x.std():.4f}   per seed {np.round(x, 4)}")
            for a, b in (("fedavg+ft", "local-only (40)"), ("v3_topo+ft", "fedavg+ft"), ("v3_ab+ft", "fedavg+ft"),
                         ("v3_ab+ft", "v3_ab_shuffled+ft"), ("simft+ft", "fedavg+ft"), ("oracle+ft", "fedavg+ft")):
                if a in v and b in v:
                    d = v[a] - v[b]
                    print(_fmt_stat(f"{a} - {b}", _stat(d), d))
            A = {k: np.array([auroc(r) for r in res[k]["runs"]]) for k in res if not k.startswith("_")}
            print("  AUROC after fine-tune:", {k: round(float(x.mean()), 4) for k, x in A.items()})
            print()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "report":
        report()
    else:
        run(a[1].split(",") if len(a) > 1 else None, [float(x) for x in a[2].split(",")] if len(a) > 2 else None)
