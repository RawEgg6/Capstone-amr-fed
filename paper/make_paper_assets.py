"""Numbers and figure for the paper, read straight from results/*.json (nothing typed by hand).
Run: .venv/bin/python paper/make_paper_assets.py   ->  paper/fig/scarcity.pdf, paper/fig/numbers.json"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from scipy import stats  # noqa: E402

from amr_fed.federated import budget_runs as BR  # noqa: E402


def mod(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SH = mod("sh", "2026-11-24-shift50-lowdata.py")
LEVELS = (0.1, 0.05, 0.03, 0.01, 0.003)
NAMES = {"era5x2": "Era (5x2)", "org10": "Organism (10)", "ratrule": "Rate + rule", "shift25": "Label inversion"}


def tag(frac):
    pct = frac * 100
    return f"f{int(round(pct)):03d}" if abs(pct - round(pct)) < 1e-9 else f"f{int(round(frac * 1000)):03d}m"


def load(split, frac):
    r = ROOT / "results"
    if split in ("era5x2", "org10"):
        p = r / f"amr_lowdata_all_{split}_{tag(frac)}.json"
        return json.load(open(p)) if p.exists() else None
    if split == "ratrule":
        p = r / f"amr_rate_rule_f{int(round(frac * 1000)):03d}.json"
        return json.load(open(p)) if p.exists() else None
    return SH.load("shift25", frac)


PAIRS = {"fed_vs_local": ("fedavg+ft", "local-only (40)"), "topo": ("v3_topo+ft", "fedavg+ft"),
         "ab": ("v3_ab+ft", "fedavg+ft"), "ab_vs_shuf": ("v3_ab+ft", "v3_ab_shuffled+ft"),
         "oracle": ("oracle+ft", "fedavg+ft")}


def ci(d):
    n = len(d)
    m = float(np.mean(d))
    if n < 2:
        return m, float("nan"), float("nan"), n, float("nan")
    se = float(np.std(d, ddof=1) / np.sqrt(n))
    t = stats.t.ppf(0.975, n - 1)
    p = float(stats.ttest_1samp(d, 0).pvalue)
    return m, m - t * se, m + t * se, n, p


out = {}
for split in NAMES:
    out[split] = {}
    for frac in LEVELS:
        res = load(split, frac)
        if not res or "fedavg" not in res:
            continue
        v = BR.part_b_values(res, "mean")
        row = {"fedavg_ft": float(v["fedavg+ft"].mean()), "local": float(v["local-only (40)"].mean())}
        for k, (a, b) in PAIRS.items():
            if a in v and b in v and len(v[a]) == len(v[b]):
                m, lo, hi, n, p = ci(v[a] - v[b])
                row[k] = dict(mean=m, lo=lo, hi=hi, n=n, p=p, pos=int((v[a] - v[b] > 0).sum()),
                              se=float(np.std(v[a] - v[b], ddof=1) / np.sqrt(len(v[a]))) if len(v[a]) > 1 else 0.0)
        out[split][str(frac)] = row
json.dump(out, open(ROOT / "paper" / "fig" / "numbers.json", "w"), indent=1)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
STYLE = {"era5x2": ("#1f77b4", "-", "o"), "org10": ("#17a2a2", "-", "s"),
         "ratrule": ("#e69f00", "--", "^"), "shift25": ("#c0392b", "--", "D")}
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), sharex=True)
titles = ["(a) Federation $-$ local-only", "(b) Label fp. $-$ FedAvg+FT", "(c) Topology fp. $-$ FedAvg+FT"]
keys = ["fed_vs_local", "ab", "topo"]
for a, key, ttl in zip(ax, keys, titles):
    a.axhline(0, color="0.5", lw=0.7)
    for split, (c, ls, mk) in STYLE.items():
        xs, ys, ses = [], [], []
        for frac in LEVELS:
            r = out[split].get(str(frac), {}).get(key)
            if r:
                xs.append(frac * 100); ys.append(r["mean"]); ses.append(r["se"])
        xs, ys, ses = map(np.array, (xs, ys, ses))
        a.plot(xs, ys, ls, color=c, marker=mk, ms=3.5, lw=1.2, label=NAMES[split])
        a.fill_between(xs, ys - ses, ys + ses, color=c, alpha=0.15, lw=0)
    a.set_xscale("log"); a.set_xticks([0.3, 1, 3, 10]); a.set_xticklabels(["0.3", "1", "3", "10"])
    a.set_title(ttl, fontsize=8); a.set_xlabel("training data per hospital (%)")
ax[0].set_ylabel(r"$\Delta$ macro-F1")
ax[0].legend(frameon=False, fontsize=6, loc="upper left", ncol=1)
fig.tight_layout(w_pad=0.8)
fig.savefig(ROOT / "paper" / "fig" / "scarcity.pdf")
print("ok")


# ---- Table I (LaTeX), read from the same numbers ----
def cell(r, k, bold_p=0.05):
    if k not in r:
        return "--"
    c = r[k]
    s = f"{c['mean']:+.4f}"
    if c["p"] < bold_p:
        s = r"\mathbf{" + s + "}"
    return f"${s}$ ({c['pos']}/{c['n']})"


rows = []
for split in NAMES:
    first = True
    for frac in (0.03, 0.01):
        r = out[split][str(frac)]
        lab = r"\multirow{2}{*}{" + NAMES[split] + "}" if first else ""
        first = False
        rows.append(" & ".join([lab, f"{frac * 100:g}\\%", f"{r['fedavg_ft']:.4f}", cell(r, "fed_vs_local"), cell(r, "topo"),
                                cell(r, "ab"), cell(r, "ab_vs_shuf"), cell(r, "oracle")]) + r" \\")
    rows[-1] += r" \midrule" if split != "shift25" else ""
head = (r"\begin{tabular}{llcccccc}" + "\n" + r"\toprule" + "\n"
        + r"\textbf{Split} & \textbf{Data} & \textbf{FedAvg+FT} & \textbf{Fed.\ $-$ local} & \textbf{Topology} & \textbf{Label} & \textbf{Label $-$ shuf.} & \textbf{Oracle}\\" + "\n"
        + r"\midrule" + "\n")
(ROOT / "paper" / "fig" / "table1.tex").write_text(head + "\n".join(rows) + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
print("table ok")


# ---- Table: full-data natural splits (5 seeds) and Table: per-hospital (org10, 3%) ----
from amr_fed.federated import budget as B  # noqa: E402


def full_rows():
    out = {}
    for split, T in (("org10", "v3_T0.25"), ("louvain", "v3_T0.5")):
        d = json.load(open(ROOT / "results" / f"amr_{split}_final_all.json"))
        r = {}
        loc = [B.local_upto(x, 32) for x in d["fedavg"]["runs"]]
        r["Local-only (32 ep.)"] = loc
        r["FedAvg"] = [B.fed_upto(x, 8) for x in d["fedavg"]["runs"]]
        r["FedAvg + FT (32+8)"] = [B.finetune_score(x) for x in d["fedavg"]["runs"]]
        r["FedProx"] = [B.fed_upto(x, 8) for x in d["fedprox"]["runs"]]
        r["FedMedian"] = [B.fed_upto(x, 8) for x in d["fedmedian"]["runs"]]
        r["Uniform"] = [B.fed_upto(x, 8) for x in d["uniform"]["runs"]]
        r["Topology"] = [B.fed_upto(x, 8) for x in d[T]["runs"]]
        r["Topology, shuffled"] = [B.fed_upto(x, 8) for x in d["v3_shuffled"]["runs"]]
        out[split] = r
    return out


fr = full_rows()
lines = []
for name in fr["org10"]:
    cells = []
    for split in ("org10", "louvain"):
        f = np.array([x["f1"] for x in fr[split][name]]); w = np.array([x["worst"] for x in fr[split][name]])
        cells += [f"{f.mean():.4f}", f"{w.mean():.4f}"]
    lines.append(name + " & " + " & ".join(cells) + r" \\")
(ROOT / "paper" / "fig" / "table_full.tex").write_text(
    "\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{\\textbf{Organism (10)}} & \\multicolumn{2}{c}{\\textbf{Louvain (3)}} \\\\\n"
    "\\textbf{Method} & \\textbf{Macro-F1} & \\textbf{Worst} & \\textbf{Macro-F1} & \\textbf{Worst} \\\\\n\\midrule\n"
    + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
json.dump({s: {k: [float(np.mean([x["f1"] for x in v])), float(np.std([x["f1"] for x in v])), float(np.mean([x["worst"] for x in v]))]
               for k, v in d.items()} for s, d in fr.items()}, open(ROOT / "paper" / "fig" / "numbers_full.json", "w"), indent=1)

d3 = json.load(open(ROOT / "results" / "amr_lowdata_all_org10_f003.json"))
runs = d3["fedavg"]["runs"]
loc = np.array([B.local_upto(r, 40)["per_client"] for r in runs])
ft = np.array([B.finetune_score(r)["per_client"] for r in runs])
dl = ft - loc
rows = [f"H{h} & {loc[:, h].mean():.3f} & {ft[:, h].mean():.3f} & ${dl[:, h].mean():+.3f}$ \\\\" for h in (0, 1, 5, 6, 9)]
(ROOT / "paper" / "fig" / "table_hosp.tex").write_text(
    "\\begin{tabular}{lccc}\n\\toprule\n\\textbf{Hospital} & \\textbf{Local} & \\textbf{FedAvg+FT} & $\\boldsymbol{\\Delta}$ \\\\\n\\midrule\n"
    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print("full+hosp ok")
