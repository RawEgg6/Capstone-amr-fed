"""Five follow-up tests (pre-registration: docs/2026-11-30-new-tests-preregistration.md). One stage per call, resume-safe, Mac CPU.

    python scripts/2026-11-30-new-tests.py <stage>          stages (run in this order by scripts/2026-11-30-queue.sh):
      rule_gate  rule_fp  inv_baselines  inv_ablation  rule_baselines  rule_ablation  nat_org10  nat_louvain3
      budget_org10  budget_louvain3  inv_full  pair_full  report
Needs ARMD_DIR. Stages that depend on the rule-only gate refuse to run unless it passed.
"""
import functools
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from amr_fed.data_loader import load_cohort_frame  # noqa: E402
from amr_fed.federated import budget_runs as BR  # noqa: E402
from amr_fed.federated import final_protocol as P  # noqa: E402
from amr_fed.federated import shift_runs as S  # noqa: E402
from amr_fed.federated.analysis import _fmt_stat, _stat  # noqa: E402
from amr_fed.federated.budget import finetune_score, fed_upto, local_upto  # noqa: E402
from amr_fed.partition import louvain_split, organism_community  # noqa: E402
from amr_fed.topology import FEATURE_NAMES  # noqa: E402

RES, FT = ROOT / "results", BR.FT_EPOCHS
SEEDS, SEEDS_NAT = (42, 43, 44, 45, 46), (42, 43, 44)
LABEL_BASED = ("homophily_mean", "history_prior_rate")


def specs() -> dict:
    d = dict(S.arm_specs())
    d["v3_topo"] = dict(BR.PART_B_ARMS["v3_topo"])
    d["v3_topo_shuffled"] = dict(BR.PART_B_ARMS["v3_topo"], personalized_shuffle=True)
    d["simft"] = dict(BR.PART_B_ARMS["simft"])
    d["fedamp"] = dict(strategy="pfl", pfl={"method": "fedamp"}, finetune_epochs=FT, compute_local=False)
    d["fedamp_s100"] = dict(strategy="pfl", pfl={"method": "fedamp", "sigma": 100.0}, finetune_epochs=FT, compute_local=False)
    d["fedgta"] = dict(strategy="pfl", pfl={"method": "fedgta"}, finetune_epochs=FT, compute_local=False)
    d["fedgta_med"] = dict(strategy="pfl", pfl={"method": "fedgta", "threshold": "median"}, finetune_epochs=FT, compute_local=False)
    d["v3_topo_labelfree"] = dict(BR.PART_B_ARMS["v3_topo"], personalized_exclude=LABEL_BASED)
    d["v3_topo_histonly"] = dict(BR.PART_B_ARMS["v3_topo"],
                                 personalized_exclude=tuple(f for f in FEATURE_NAMES if f != "history_prior_rate"))
    return d


NAT = {"org10": (lambda d, s: organism_community(d, n_clients=10, seed=s), 10),
       "louvain3": (lambda d, s: louvain_split(d, 3, s), 3)}
BASELINES = ["simft", "fedamp", "fedamp_s100", "fedgta", "fedgta_med"]
ABLATION = ["v3_topo_labelfree", "v3_topo_histonly"]

STAGES = {   # name -> (kind, experiment/split, train_frac, arms, out file, needs rule gate)
    "rule_gate": ("shift", "rule25", 0.03, ["fedavg", "oracle"], "amr_rule_f030.json", False),
    "rule_fp": ("shift", "rule25", 0.03, ["v3_ab", "v3_ab_shuffled", "v3_topo", "v3_topo_shuffled"], "amr_rule_f030.json", True),
    "inv_baselines": ("shift", "shift25", 0.03, BASELINES, "amr_inversion_f030.json", False),
    "inv_ablation": ("shift", "shift25", 0.03, ABLATION, "amr_inversion_f030.json", False),
    "rule_baselines": ("shift", "rule25", 0.03, BASELINES, "amr_rule_f030.json", True),
    "rule_ablation": ("shift", "rule25", 0.03, ABLATION, "amr_rule_f030.json", True),
    "nat_org10": ("nat", "org10", 0.03, ["fedamp", "fedamp_s100", "fedgta", "fedgta_med"], "amr_pfl_org10_f003.json", False),
    "nat_louvain3": ("nat", "louvain3", 0.03, ["fedamp", "fedamp_s100", "fedgta", "fedgta_med"], "amr_pfl_louvain3_f003.json", False),
    "inv_full": ("shift", "shift25", 1.0, ["fedavg", "oracle", "v3_ab", "v3_ab_shuffled", "v3_topo", "v3_topo_shuffled"],
                 "amr_inversion_full.json", False),
}


def _load(p):
    return json.load(open(p)) if p.exists() else {}


def _values(res, metric="mean"):
    return {k: np.array([finetune_score(r)[metric] for r in v["runs"]]) for k, v in res.items()
            if isinstance(v, dict) and "runs" in v and v["runs"] and v["runs"][0].get("finetune")}


def gate_ok(path=RES / "amr_rule_f030.json") -> bool:
    v = _values(_load(path))
    return "oracle" in v and "fedavg" in v and _stat(v["oracle"] - v["fedavg"])["lo"] > 0


def _kw(df, part, n, frac, seeds):
    return dict(seeds=seeds, df=df, rounds=8, local_epochs=BR.LOCAL_EPOCHS, local_only_epochs=40, hidden=128,
                partition_fn=part, n_clients=n, train_frac=frac)


def _run(out, arms, kw, prefix):
    import ray
    os.environ.pop("AMR_RNG_PROBE", None)   # SIGFPE guard, see AGENTS.md
    sp = specs()
    res = BR.run_part(_load(out), {k: sp[k] for k in arms}, prefix=prefix, kw=kw,
                      checkpoint=lambda r: P.save_json(r, out), ray_shutdown=ray.shutdown)
    P.save_json(res, out)


def stage(name):
    if name in STAGES:
        kind, exp, frac, arms, fn, needs_gate = STAGES[name]
        out = RES / fn
        if needs_gate and not gate_ok():
            print(f"{name}: the rule-only headroom gate has not passed; per the pre-registration nothing else is run")
            return
        if name == "inv_full" and not out.exists():       # start from the 3-seed full-data run of notebook 22
            old = _load(RES / "amr_shift_shift25_S.json")
            old.pop("_partial", None)
            seeded = {"_partial": {k: {str(s): r for s, r in zip(v["seeds"], v["runs"])} for k, v in old.items()
                                   if isinstance(v, dict) and "runs" in v}}
            P.save_json(seeded, out)
        df0 = load_cohort_frame()
        if kind == "shift":
            dfx, part = S.build(exp, df0)
            _run(out, arms, _kw(dfx, part, 10, frac, SEEDS), f"{name}/{frac}")
        else:
            part, n = NAT[exp]
            _run(out, arms, _kw(df0, part, n, frac, SEEDS_NAT), f"{name}/{frac}")
    elif name.startswith("budget_"):
        sp_name = name.split("_", 1)[1]
        part, n = NAT[sp_name]
        out = RES / f"amr_budget_{sp_name}_A_f003.json"
        import ray
        os.environ.pop("AMR_RNG_PROBE", None)
        res = BR.run_part(_load(out), BR.PART_A_ARMS, prefix=f"{name}/0.03",
                          kw=dict(seeds=SEEDS, df=load_cohort_frame(), rounds=8, local_epochs=BR.LOCAL_EPOCHS, hidden=128,
                                  partition_fn=part, n_clients=n, train_frac=0.03),
                          checkpoint=lambda r: P.save_json(r, out), ray_shutdown=ray.shutdown)
        P.save_json(res, out)
    elif name == "pair_full":
        import importlib.util
        spec = importlib.util.spec_from_file_location("pl", ROOT / "scripts" / "2026-11-25-pair-rate-lowdata.py")
        pl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pl)
        import ray
        os.environ.pop("AMR_RNG_PROBE", None)
        out = RES / "amr_pairrate_full.json"
        kw = dict(seeds=SEEDS, df=pl.data(), rounds=8, local_epochs=BR.LOCAL_EPOCHS, local_only_epochs=40, hidden=128,
                  n_clients=pl.pr.N_HOSP, train_frac=1.0, partition_fn=pl.pr.partition_fn)
        res = BR.run_part(_load(out), {k: pl.ARMS[k] for k in ("fedavg", "oracle")}, prefix="pair_full/1.0", kw=kw,
                          checkpoint=lambda r: P.save_json(r, out), ray_shutdown=ray.shutdown)
        P.save_json(res, out)
        v = _values(res)
        d = v["oracle"] - v["fedavg"]
        print(_fmt_stat("pair-rate FULL data: oracle+ft - fedavg+ft", _stat(d), d))
        print("GATE PASSED" if _stat(d)["lo"] > 0 else "GATE FAILED: stop; report a null result")
    else:
        raise SystemExit(f"unknown stage {name}")


def _table(path, base="fedavg", extra=()):
    v = _values(_load(path))
    if base not in v:
        print(f"{path.name}: no {base} yet")
        return
    print(f"\n=== {path.name}  (unweighted mean F1 after fine-tune; paired by seed vs {base}+ft)")
    for k, x in v.items():
        line = f"  {k:<20}{x.mean():.4f} +/- {x.std():.4f}"
        if k != base:
            d = x - v[base]
            st = _stat(d)
            line += f"   vs {base}: {d.mean():+.4f} [{st['lo']:+.4f}, {st['hi']:+.4f}] {int((d > 0).sum())}/{len(d)}"
        print(line)
    for a, b in extra:
        if a in v and b in v:
            d = v[a] - v[b]
            print(_fmt_stat(f"  {a} - {b}", _stat(d), d))


def report():
    inv = [("v3_ab", "v3_ab_shuffled"), ("v3_topo", "v3_topo_shuffled"), ("v3_ab", "v3_topo"), ("v3_topo_labelfree", "v3_topo"),
           ("v3_topo_histonly", "v3_topo"), ("oracle", "v3_ab"), ("simft", "v3_ab"), ("fedgta_med", "v3_ab")]
    for f in ("amr_inversion_f030.json", "amr_rule_f030.json", "amr_inversion_full.json", "amr_pairrate_full.json"):
        _table(RES / f, extra=inv)
    for sp in NAT:
        lo = _values(_load(RES / f"amr_lowdata_all_{sp}_f003.json"))
        nw = _values(_load(RES / f"amr_pfl_{sp}_f003.json"))
        if lo and nw:
            print(f"\n=== {sp} at 3% (seeds 42-44): new baselines vs FedAvg+FT from the earlier run")
            for k, x in nw.items():
                d = x - lo["fedavg"]
                print(_fmt_stat(f"  {k} - fedavg", _stat(d), d))
    for sp in NAT:
        p = RES / f"amr_budget_{sp}_A_f003.json"
        if p.exists():
            r = _load(p)
            r.pop("_partial", None)
            if "long" in r and "ft8" in r:
                print(f"\n=== budget control at 3%: {sp}")
                print(BR.part_a_report(r))


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "report"
    report() if a == "report" else stage(a)
