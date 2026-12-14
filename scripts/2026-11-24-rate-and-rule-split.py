"""Split C: hospitals that differ in resistance RATES and in a few drugs' RULE, then every method at five data levels.

10 equal hospitals = 2 groups of 5 (patients assigned by a hash of the patient id, so no natural structure to lean on).
Antibiotics are split at random (fixed seed) into four sets:
  UP/DOWN  (25% each)  rate shift: group 0 raises the resistant rate on set A and lowers it on set B; group 1 the opposite
                       (susceptible -> resistant with prob 0.30, resistant -> susceptible with prob 0.50, jittered per hospital)
  INVERT   (25%)       rule change: group 1 has these antibiotics' labels inverted (as notebook 22 shift25)
  SAME     (25%)       untouched
Labels are synthetic here; the point is whether federation / grouping behave differently once hospitals really differ.
Arms: fedavg (+ local-only 40), v3_topo, v3_ab, v3_ab_shuffled, simft (not below 0.5%), oracle (true group), all + same 8-epoch fine-tune.
Levels: 10%, 5%, 3%, 1%, 0.3% of each hospital's train/val patients (same test patients). Seeds 42-44.
Run:    ARMD_DIR=... python scripts/2026-11-24-rate-and-rule-split.py run [fracs]     (resume-safe)
Report: python scripts/2026-11-24-rate-and-rule-split.py report | table
"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from amr_fed.federated import budget_runs as BR  # noqa: E402
from amr_fed.federated import final_protocol as P  # noqa: E402
from amr_fed.federated.analysis import _fmt_stat, _stat  # noqa: E402

FRACS, SEEDS = (0.1, 0.05, 0.03, 0.01, 0.003), (42, 43, 44)
ARM_KEYS = ("fedavg", "v3_topo", "v3_ab", "v3_ab_shuffled", "simft", "oracle")
P_UP, P_DOWN, JITTER = 0.30, 0.50, 0.25
RES = ROOT / "results"


def path(frac):
    return RES / f"amr_rate_rule_f{int(round(frac * 1000)):03d}.json"


def sets(df, seed=0):
    from amr_fed.data_loader import ABX
    abx = np.random.default_rng(seed).permutation(sorted(df[ABX].unique()))
    q = len(abx) // 4
    return {"A": set(abx[:q]), "B": set(abx[q:2 * q]), "INVERT": set(abx[2 * q:3 * q]), "SAME": set(abx[3 * q:])}


def hospital_of(df) -> pd.Series:
    from amr_fed.data_loader import PK
    pk = pd.Series(sorted(df[PK].unique()))
    return pd.Series((pd.util.hash_pandas_object(pk, index=False).to_numpy() % 10).astype(int), index=pk.to_numpy(), name="hospital")


def partition_fn(df, seed):
    return hospital_of(df)   # fixed by patient id: the data differs by hospital, not the assignment


def make_df(df):
    """Copy of df with the per-group label changes described in the module docstring."""
    from amr_fed.data_loader import ABX, PK
    out = df.copy()
    S = sets(out)
    hosp = out[PK].map(hospital_of(out)).to_numpy()
    grp = hosp // 5
    jit = np.clip(1 + JITTER * np.random.default_rng(1).standard_normal(10), 0.4, 1.6)[hosp]
    u = np.random.default_rng(2).random(len(out))
    y = out["label"].to_numpy().copy()
    a = out[ABX]
    inA, inB, inv = a.isin(S["A"]).to_numpy(), a.isin(S["B"]).to_numpy(), a.isin(S["INVERT"]).to_numpy()
    up = ((grp == 0) & inA) | ((grp == 1) & inB)       # raise resistant rate
    down = ((grp == 1) & inA) | ((grp == 0) & inB)     # lower it
    y_new = y.copy()
    y_new[up & (y == 0) & (u < P_UP * jit)] = 1
    y_new[down & (y == 1) & (u < P_DOWN * jit)] = 0
    flip = inv & (grp == 1)
    y_new[flip] = 1 - y_new[flip]
    out["label"] = y_new.astype("int8")
    return out


def rate_table(df2):
    """Per drug set: resistant rate of each group (mean over its hospitals) and the ratio."""
    from amr_fed.data_loader import ABX, PK
    S = sets(df2)
    hosp = df2[PK].map(hospital_of(df2))
    rows = []
    for name, drugs in S.items():
        m = df2[ABX].isin(drugs)
        r = df2[m].groupby(hosp[m])["label"].mean()
        lo, hi = r.min(), r.max()
        rows.append((name, f"{100 * r[:5].mean():.0f}%", f"{100 * r[5:].mean():.0f}%", f"{100 * lo:.0f}-{100 * hi:.0f}%", round(hi / max(lo, 1e-9), 1)))
    return pd.DataFrame(rows, columns=["drug set", "group 0 rate", "group 1 rate", "hospital range", "max/min"])


def run(fracs=None):
    import ray
    from amr_fed.data_loader import load_cohort_frame
    df = make_df(load_cohort_frame())
    RES.mkdir(exist_ok=True)
    arms = {k: dict(BR.PART_B_ARMS[k]) for k in ARM_KEYS}
    for frac in (fracs or FRACS):
        p = path(frac)
        res = json.load(open(p)) if p.exists() else {}
        kw = dict(seeds=SEEDS, df=df, rounds=8, local_epochs=BR.LOCAL_EPOCHS, local_only_epochs=40, hidden=128,
                  n_clients=10, train_frac=frac, partition_fn=partition_fn)
        for key in arms:
            if key == "simft" and frac < 0.005:
                print(f"SKIP {frac} simft: nothing to select on at this size", flush=True)
                continue
            try:
                res = BR.run_part(res, arms, prefix=f"ratrule/{frac}", kw=kw, run_arms=[key],
                                  checkpoint=lambda r, p=p: P.save_json(r, p), ray_shutdown=ray.shutdown)
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {frac} {key}: {type(e).__name__}: {e}", flush=True)
        P.save_json(res, p)
        print(f"DONE {frac}", flush=True)


def report():
    for frac in FRACS:
        p = path(frac)
        if not p.exists():
            continue
        res = json.load(open(p))
        if "fedavg" not in res:
            continue
        print(f"######## rate+rule split, {frac * 100:g}% of each hospital's data ########")
        v = BR.part_b_values(res, "mean")
        for k, x in v.items():
            print(f"  {k:<22}{x.mean():.4f} +/- {x.std():.4f}   per seed {np.round(x, 4)}")
        for a, b in (("fedavg+ft", "local-only (40)"), ("v3_topo+ft", "fedavg+ft"), ("v3_ab+ft", "fedavg+ft"),
                     ("v3_ab+ft", "v3_ab_shuffled+ft"), ("simft+ft", "fedavg+ft"), ("oracle+ft", "fedavg+ft"),
                     ("oracle+ft", "local-only (40)")):
            if a in v and b in v:
                d = v[a] - v[b]
                print(_fmt_stat(f"{a} - {b}", _stat(d), d))
        print()


def table():
    from amr_fed.data_loader import load_cohort_frame
    print(rate_table(make_df(load_cohort_frame())).to_string(index=False))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "report":
        report()
    elif a and a[0] == "table":
        table()
    else:
        run([float(x) for x in a[1].split(",")] if len(a) > 1 else None)
