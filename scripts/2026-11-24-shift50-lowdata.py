"""Injected rule change (notebook 22: shift25 / shift50) at five low-data levels, with the shuffled control that was never run.

10 hospitals = 2 eras x 5; the later-era group has the labels of 25% / 50% of the antibiotics inverted (synthetic).
Arms: fedavg (+ local-only 40), v3_topo, v3_ab, v3_ab_shuffled, oracle (true era group); each ends with the same 8-epoch fine-tune.
Levels: 10%, 5%, 3%, 1%, 0.3% of each hospital's train/val patients (same test patients). Seeds 42-44.
Run: ARMD_DIR=... python scripts/2026-11-24-shift50-lowdata.py run shift25|shift50 [fracs|-] [seeds, e.g. 45,46 -> separate file, merged by report]   (resume-safe)   |   report shift25|shift50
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
from amr_fed.federated import shift_runs as SR  # noqa: E402
from amr_fed.federated.analysis import _fmt_stat, _stat  # noqa: E402

FRACS, SEEDS = (0.1, 0.05, 0.03, 0.01, 0.003), (42, 43, 44)
ARM_KEYS = ("fedavg", "v3_topo", "v3_ab", "v3_ab_shuffled", "oracle")
RES = ROOT / "results"


def path(exp, frac, seeds=SEEDS):
    extra = "" if tuple(seeds) == SEEDS else "_s" + "-".join(map(str, seeds))   # extra seeds go to their own file
    return RES / f"amr_{exp}_low{extra}_f{int(round(frac * 1000)):03d}.json"


def run(exp, fracs=None, seeds=SEEDS):
    import ray
    from amr_fed.data_loader import load_cohort_frame
    df, part = SR.build(exp, load_cohort_frame())
    RES.mkdir(exist_ok=True)
    arms = {k: dict(BR.PART_B_ARMS[k]) for k in ARM_KEYS}
    for frac in (fracs or FRACS):
        p = path(exp, frac, seeds)
        res = json.load(open(p)) if p.exists() else {}
        kw = dict(seeds=tuple(seeds), df=df, rounds=8, local_epochs=BR.LOCAL_EPOCHS, local_only_epochs=40, hidden=128,
                  n_clients=10, train_frac=frac, partition_fn=part)
        for key in arms:
            try:
                res = BR.run_part(res, arms, prefix=f"{exp}/{frac}", kw=kw, run_arms=[key],
                                  checkpoint=lambda r, p=p: P.save_json(r, p), ray_shutdown=ray.shutdown)
            except Exception as e:  # noqa: BLE001
                print(f"FAILED {frac} {key}: {type(e).__name__}: {e}", flush=True)
        P.save_json(res, p)
        print(f"DONE {frac}", flush=True)


EXTRA_SEEDS = (45, 46)


def load(exp, frac):
    """Base seeds (42-44) plus the extra seeds (45, 46) when that file exists, arm by arm."""
    p = path(exp, frac)
    if not p.exists():
        return None
    res = json.load(open(p))
    q = path(exp, frac, EXTRA_SEEDS)
    if q.exists():
        more = json.load(open(q))
        for k, v in more.items():
            if not k.startswith("_") and k in res and not k.startswith("_"):
                res[k] = {"seeds": res[k]["seeds"] + v["seeds"], "runs": res[k]["runs"] + v["runs"]}
    return res


def report(exp):
    for frac in FRACS:
        res = load(exp, frac)
        if res is None:
            continue
        if "fedavg" not in res:
            continue
        print(f"######## {exp}, {frac * 100:g}% of each hospital's data ########")
        v = BR.part_b_values(res, "mean")
        for k, x in v.items():
            print(f"  {k:<22}{x.mean():.4f} +/- {x.std():.4f}   per seed {np.round(x, 4)}")
        for a, b in (("fedavg+ft", "local-only (40)"), ("oracle+ft", "fedavg+ft"), ("v3_ab+ft", "fedavg+ft"),
                     ("v3_ab+ft", "v3_ab_shuffled+ft"), ("v3_topo+ft", "fedavg+ft"), ("oracle+ft", "v3_ab+ft")):
            if a in v and b in v:
                d = v[a] - v[b]
                print(_fmt_stat(f"{a} - {b}", _stat(d), d))
        print()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "report":
        report(a[1])
    else:
        run(a[1], [float(x) for x in a[2].split(",")] if len(a) > 2 and a[2] != "-" else None,
            tuple(int(x) for x in a[3].split(",")) if len(a) > 3 else SEEDS)
