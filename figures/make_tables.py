"""Number tables for the 'no fine-tune, no shuffled' figure set. READ-ONLY on results/.

Run: python3 figures/make_tables.py
Writes figures/no_finetune_no_shuffled/tables.md and tables.csv
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "no_finetune_no_shuffled"
OUT.mkdir(exist_ok=True)
SPLITS = {"louvain": "Louvain split (3 hospitals)", "org10": "Organism split (10 hospitals)"}


def load(n):
    return json.load(open(ROOT / "results" / n))


def col(runs, key):
    return np.array([r[key] for r in runs], float)


def fmt(x):
    return f"{x.mean():.4f} ± {x.std():.4f}"  # population sd, as in docs/


md, rows = [], []


def table(title, header, body):
    md.append(f"### {title}\n")
    md.append("| " + " | ".join(header) + " |")
    md.append("|" + "---|" * len(header))
    for b in body:
        md.append("| " + " | ".join(b) + " |")
        rows.append([title] + b)
    md.append("")


# ---- splits: F1 / worst hospital / AUROC (mean ± sd over 5 seeds) ----
for s, name in SPLITS.items():
    d = load(f"amr_{s}_final_all.json")
    assert not d["_partial"]
    T = d["_meta"]["chosen_T"]
    fa = d["fedavg"]["runs"]
    body = [["Local-only", fmt(col(fa, "val_local")), fmt(col(fa, "val_worst_local")), fmt(col(fa, "val_local_auroc"))]]
    for lab, k in [("FedAvg", "fedavg"), (f"Topo personalized (T={T:g})", f"v3_T{T:g}"),
                   ("Uniform weights", "uniform"), ("Topo", "topo"), ("FedProx", "fedprox"), ("FedMedian", "fedmedian")]:
        r = d[k]["runs"]
        body.append([lab, fmt(col(r, "phc_f1")), fmt(col(r, "phc_worst")), fmt(col(r, "phc_auroc"))])
    table(f"{name}: test results, mean ± sd over 5 seeds",
          ["Method", "F1 (per-hospital cutoffs)", "Worst-hospital F1", "AUROC"], body)

# ---- low data (notebook 18, ward-mixture partition) ----
reg = load("amr_regimes_all.json")
body = []
for k, lab in [("scarcity_f1", "100%"), ("scarcity_f0.25", "25%"), ("scarcity_f0.1", "10%"), ("scarcity_f0.03", "3%")]:
    rs = reg[k]["runs"]
    loc = np.array([np.mean(r["val_local_per_client"]) for r in rs])
    fed = np.array([np.mean(r["phc_per_client"]) for r in rs])
    g = fed - loc
    h = 2.776 * g.std(ddof=1) / np.sqrt(len(g))
    body.append([lab, fmt(loc), fmt(fed), f"{g.mean():+.4f} [{g.mean()-h:+.4f}, {g.mean()+h:+.4f}]", f"{(g > 0).sum()}/5"])
table("Low data (10-hospital ward-mixture partition): mean test F1 over hospitals, mean ± sd over 5 seeds",
      ["Data kept", "Local-only", "FedAvg", "FedAvg − local-only (95% CI)", "Seeds > 0"], body)

# ---- new hospital ----
for key, name in [("newsite_median", "median-sized"), ("newsite_smallest", "smallest")]:
    rs = reg[key]["runs"]
    ks = list(rs[0]["ks"].keys())
    body = []
    for k in ks:
        sc = np.array([r["ks"][k]["scratch"]["f1"] for r in rs])
        zs = np.array([r["ks"][k]["zero_shot"]["f1"] for r in rs])
        g = zs - sc
        h = 2.776 * g.std(ddof=1) / np.sqrt(len(g))
        body.append([str(k), fmt(sc), fmt(zs), f"{g.mean():+.4f} [{g.mean()-h:+.4f}, {g.mean()+h:+.4f}]"])
    table(f"New hospital ({name}): test F1, mean ± sd over 5 seeds",
          ["Labelled patients", "Train from scratch", "Federated model, no local training", "Difference (95% CI)"], body)

(OUT / "tables.md").write_text("\n".join(md))
with open(OUT / "tables.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("\n".join(md))
