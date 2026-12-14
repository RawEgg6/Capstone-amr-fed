"""Paper figures. READ-ONLY on results/: loads the JSON, writes PNG/SVG/CSV into figures/.

Run: python3 figures/make_figures.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
NOFT = "--no-finetune" in sys.argv  # separate set without any fine-tuned arm
NOSHUF = "--no-shuffled" in sys.argv  # separate set without the shuffled-fingerprint control
_tag = "_".join(t for t, on in [("no_finetune", NOFT), ("no_shuffled", NOSHUF)] if on)
OUT = Path(__file__).resolve().parent / _tag
OUT.mkdir(exist_ok=True)
T975 = 2.776  # t critical, 95% two-sided, df = 4 (5 seeds)

# palette slots 1-3 (blue, orange, aqua) in fixed order; text stays in ink tokens
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8985"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.facecolor": SURF, "figure.facecolor": SURF,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.facecolor": SURF,
})

SPLITS = {"louvain": "Louvain split (3 hospitals)", "org10": "Organism split (10 hospitals)"}
rows_csv = []


def load(name):
    return json.load(open(RES / name))


def ci(x):
    x = np.asarray(x, float)
    h = T975 * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), h


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def seeds_of(d, arm, key):
    return np.array([r[key] for r in d[arm]["runs"]], float)


# ---------- final-protocol arms (per seed, primary metric) ----------
ARMS = [  # key, label, metric key, colour
    ("local", "Local-only", GRAY),
    ("fedavg", "FedAvg", BLUE),
    ("ft", "FedAvg + fine-tune", AQUA),
    ("v3", "Topo personalized", ORANGE),
    ("v3_shuffled", "Topo personalized, shuffled", "#f0a98a"),
    ("uniform", "Uniform weights", "#9b9a96"),
    ("topo", "Topo", "#6b6a66"),
    ("fedprox", "FedProx", "#b8c7e0"),
    ("fedmedian", "FedMedian", "#c9c8c3"),
]


if NOFT:
    ARMS = [a for a in ARMS if a[0] != "ft"]
if NOSHUF:
    ARMS = [a for a in ARMS if a[0] != "v3_shuffled"]


def arm_scores(d, key):
    if key == "local":
        return seeds_of(d, "fedavg", "val_local")
    if key == "ft":
        return seeds_of(d, "fedavg", "ft_f1")
    if key == "v3":
        return seeds_of(d, f"v3_T{d['_meta']['chosen_T']:g}", "phc_f1")
    return seeds_of(d, key, "phc_f1")


FINAL = {s: load(f"amr_{s}_final_all.json") for s in SPLITS}
assert not any(FINAL[s]["_partial"] for s in SPLITS), "final files incomplete"
SC = {s: {k: arm_scores(FINAL[s], k) for k in [a[0] for a in ARMS]} for s in SPLITS}
for s in SPLITS:
    for k, lab, _ in ARMS:
        m, sd = SC[s][k].mean(), SC[s][k].std()
        rows_csv.append([f"final_{s}", lab, "test macro-F1", f"{m:.4f}", f"{sd:.4f}"])

# ---------- Fig 1: all arms on both splits ----------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharex=False)
for ax, s in zip(axs, SPLITS):
    order = list(range(len(ARMS)))[::-1]
    for y, i in zip(range(len(ARMS)), order):
        k, lab, col = ARMS[i]
        v = SC[s][k]
        ax.scatter(v, [y] * len(v), s=14, color=col, alpha=0.45, zorder=2, linewidths=0)
        ax.errorbar(v.mean(), y, xerr=v.std(), fmt="o", color=col, ms=7,
                    mec=SURF, mew=1.5, capsize=3, lw=1.5, zorder=3)
    ax.set_yticks(range(len(ARMS)))
    ax.set_yticklabels([ARMS[i][1] for i in order])
    ax.set_title(SPLITS[s], loc="left", fontsize=11, color=INK)
    ax.set_xlabel("Test macro-F1 (dots = 5 seeds, marker = mean ± sd)")
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.grid(axis="y", visible=False)
fig.suptitle("Federated vs local-only on two different hospital partitions", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "fig1_arms_by_split")

# ---------- Fig 2: paired gap vs local-only ----------
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
gaps = [("fedavg", "FedAvg", BLUE), ("ft", "FedAvg +\nfine-tune", AQUA), ("v3", "Topo\npersonalized", ORANGE),
        ("uniform", "Uniform", GRAY)]
if NOFT:
    gaps = [g for g in gaps if g[0] != "ft"]
for ax, s in zip(axs, SPLITS):
    for x, (k, lab, col) in enumerate(gaps):
        diff = SC[s][k] - SC[s]["local"]
        m, h = ci(diff)
        ax.bar(x, m, color=col, width=0.55)
        ax.errorbar(x, m, yerr=h, color=INK, capsize=4, lw=1.4)
        ax.scatter([x] * 5, diff, s=12, color=INK, alpha=0.4, zorder=3, linewidths=0)
        top = max(m + h, diff.max())
        ax.text(x, top + 0.0007, f"{m:+.4f}", ha="center", fontsize=9, color=INK2,
                bbox=dict(fc=SURF, ec="none", pad=1.5), zorder=5)
        rows_csv.append([f"gap_{s}", lab.replace("\n", " "), "paired diff vs local-only", f"{m:.4f}", f"95% CI ±{h:.4f}"])
    ax.axhline(0, color=INK2, lw=1)
    ax.set_ylim(-0.0055, 0.0135)
    ax.set_xticks(range(len(gaps)))
    ax.set_xticklabels([g[1] for g in gaps])
    ax.set_title(SPLITS[s], loc="left", fontsize=11, color=INK)
    ax.grid(axis="x", visible=False)
axs[0].set_ylabel("F1 gain over local-only\n(paired by seed, 95% CI)")
fig.suptitle("Federation's gain over local-only: small when hospitals have plenty of data", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "fig2_gain_over_local")

# ---------- Fig 3: low-data curve (notebook 18) ----------
reg = load("amr_regimes_all.json")
FR = [("scarcity_f1", "100%"), ("scarcity_f0.25", "25%"), ("scarcity_f0.1", "10%"), ("scarcity_f0.03", "3%")]


def reg_scores(key):
    rs = reg[key]["runs"]
    return {
        "local": np.array([np.mean(r["val_local_per_client"]) for r in rs]),
        "fedavg": np.array([np.mean(r["phc_per_client"]) for r in rs]),
        "ft": np.array([np.mean(r["finetune"]["per_client"]) for r in rs]),
        "rows": int(np.mean([sum(r["sizes"]) for r in rs]) / 10),
    }


RS = [reg_scores(k) for k, _ in FR]
x = np.arange(len(FR))
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
ax = axs[0]
for k, lab, col in [a for a in [("local", "Local-only", GRAY), ("fedavg", "FedAvg", BLUE), ("ft", "FedAvg + fine-tune", AQUA)] if not (NOFT and a[0] == "ft")]:
    m = np.array([r[k].mean() for r in RS])
    sd = np.array([r[k].std() for r in RS])
    ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.15, lw=0)
    ax.plot(x, m, "-o", color=col, lw=2, ms=7, mec=SURF, mew=1.5, label=lab)
    for xi, mi in zip(x, m):
        rows_csv.append([f"lowdata_{FR[xi][1]}", lab, "mean test F1 over hospitals", f"{mi:.4f}", ""])
ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab in FR])
ax.set_xlabel("Share of each hospital's training data kept")
ax.set_ylabel("Test macro-F1 (mean over 10 hospitals)")
ax.set_title("Local-only falls faster as data shrinks", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, loc="lower left")
ax = axs[1]
gap_arms = [("fedavg", "FedAvg − local-only", BLUE), ("ft", "FedAvg+fine-tune − local-only", AQUA)]
if NOFT:
    gap_arms = gap_arms[:1]
for j, (k, lab, col) in enumerate(gap_arms):
    ms, hs = zip(*[ci(r[k] - r["local"]) for r in RS])
    off = (j - (len(gap_arms) - 1) / 2) * 0.28
    ax.bar(x + off, ms, width=0.26 if len(gap_arms) > 1 else 0.4, color=col, label=lab)
    ax.errorbar(x + off, ms, yerr=hs, fmt="none", color=INK, capsize=3, lw=1.3)
    for xi, m_, h_ in zip(x, ms, hs):
        rows_csv.append([f"lowdata_gap_{FR[xi][1]}", lab, "paired diff", f"{m_:.4f}", f"95% CI ±{h_:.4f}"])
ax.axhline(0, color=INK2, lw=1)
ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab in FR])
ax.set_xlabel("Share of each hospital's training data kept")
ax.set_ylabel("F1 gain over local-only (95% CI)")
ax.set_title("The federated advantage grows", loc="left", fontsize=11, color=INK)
ax.legend(frameon=False, loc="upper left")
ax.grid(axis="x", visible=False)
fig.suptitle("Low-data regime (10-hospital ward-mixture partition, 5 seeds)", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "fig3_low_data_curve")

# ---------- Fig 4: new hospital (notebook 18 part B) ----------
KS = ["25", "100", "400", "all"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
for ax, (key, title) in zip(axs, [("newsite_median", "New hospital: median size"),
                                  ("newsite_smallest", "New hospital: smallest")]):
    rs = reg[key]["runs"]
    kk = list(rs[0]["ks"].keys())
    assert [str(k) for k in kk][:3] == KS[:3], kk
    for mode, lab, col in [("scratch", "Train from scratch", GRAY), ("zero_shot", "Federated model, no local training", BLUE),
                           ("finetune", "Federated model + fine-tune", AQUA)]:
        if NOFT and mode == "finetune":
            continue
        vals = np.array([[r["ks"][k][mode]["f1"] for k in kk] for r in rs])
        m, sd = vals.mean(0), vals.std(0)
        xs = np.arange(len(kk))
        ax.fill_between(xs, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.plot(xs, m, "-o", color=col, lw=2, ms=6, mec=SURF, mew=1.5, label=lab)
        for xi, mi in zip(xs, m):
            rows_csv.append([f"newsite_{key[8:]}_k={kk[xi]}", lab, "test F1", f"{mi:.4f}", ""])
    ax.set_xticks(range(len(kk)))
    ax.set_xticklabels([("all" if str(k) == "all" else k) for k in kk])
    ax.set_xlabel("Labelled patients available at the new hospital")
    ax.set_title(title, loc="left", fontsize=11, color=INK)
axs[0].set_ylabel("Test macro-F1 (mean ± sd, 5 seeds)")
axs[0].legend(frameon=False, loc="lower right")
fig.suptitle("A federated model helps a brand-new hospital with few labelled patients\n(10-hospital ward-mixture partition, 5 seeds)", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "fig4_new_hospital")

# ---------- Fig 5: low-data curve (left of fig 3) + new smallest hospital (right of fig 4) ----------
fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
ax = axs[0]
for k, lab, col in [a for a in [("local", "Local-only", GRAY), ("fedavg", "FedAvg", BLUE), ("ft", "FedAvg + fine-tune", AQUA)]
                    if not (NOFT and a[0] == "ft")]:
    m = np.array([r[k].mean() for r in RS])
    sd = np.array([r[k].std() for r in RS])
    ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.15, lw=0)
    ax.plot(x, m, "-o", color=col, lw=2, ms=7, mec=SURF, mew=1.5, label=lab)
ax.set_xticks(x)
ax.set_xticklabels([lab for _, lab in FR])
ax.set_xlabel("Share of each hospital's training data kept")
ax.set_ylabel("Test macro-F1 (mean ± sd, 5 seeds)")
ax.set_title("All hospitals: local-only falls faster as data shrinks", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, loc="lower left")
ax = axs[1]
rs = reg["newsite_smallest"]["runs"]
kk = list(rs[0]["ks"].keys())
for mode, lab, col in [("scratch", "Train from scratch", GRAY), ("zero_shot", "Federated model, no local training", BLUE),
                       ("finetune", "Federated model + fine-tune", AQUA)]:
    if NOFT and mode == "finetune":
        continue
    vals = np.array([[r["ks"][k][mode]["f1"] for k in kk] for r in rs])
    m, sd = vals.mean(0), vals.std(0)
    xs = np.arange(len(kk))
    ax.fill_between(xs, m - sd, m + sd, color=col, alpha=0.15, lw=0)
    ax.plot(xs, m, "-o", color=col, lw=2, ms=6, mec=SURF, mew=1.5, label=lab)
ax.set_xticks(range(len(kk)))
ax.set_xticklabels(["all" if str(k) == "all" else k for k in kk])
ax.set_xlabel("Labelled patients available at the new hospital")
ax.set_ylabel("Test macro-F1 (mean ± sd, 5 seeds)")
ax.set_title("A new (smallest) hospital joins the federation", loc="left", fontsize=10.5, color=INK)
ax.legend(frameon=False, loc="lower right")
fig.suptitle("Federation helps when data is scarce (10-hospital ward-mixture partition, 5 seeds)", x=0.01, ha="left", fontsize=13)
fig.tight_layout()
save(fig, "fig5_scarcity_combined")

# ---------- Fig 6 (no-finetune, no-shuffled set only): gain bars (right of fig 3) + new hospital (right of fig 4) ----------
if NOFT and NOSHUF:
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axs[0]
    ms, hs = zip(*[ci(r["fedavg"] - r["local"]) for r in RS])
    ax.bar(x, ms, width=0.4, color=BLUE, label="FedAvg − local-only")
    ax.errorbar(x, ms, yerr=hs, fmt="none", color=INK, capsize=3, lw=1.3)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in FR])
    ax.set_xlabel("Share of each hospital's training data kept")
    ax.set_ylabel("F1 gain over local-only (95% CI)")
    ax.set_title("All hospitals: the federated advantage grows", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    rs = reg["newsite_smallest"]["runs"]
    kk = list(rs[0]["ks"].keys())
    for mode, lab, col in [("scratch", "Train from scratch", GRAY), ("zero_shot", "Federated model, no local training", BLUE)]:
        vals = np.array([[r["ks"][k][mode]["f1"] for k in kk] for r in rs])
        m, sd = vals.mean(0), vals.std(0)
        xs = np.arange(len(kk))
        ax.fill_between(xs, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        ax.plot(xs, m, "-o", color=col, lw=2, ms=6, mec=SURF, mew=1.5, label=lab)
    ax.set_xticks(range(len(kk)))
    ax.set_xticklabels(["all" if str(k) == "all" else k for k in kk])
    ax.set_xlabel("Labelled patients available at the new hospital")
    ax.set_ylabel("Test macro-F1 (mean ± sd, 5 seeds)")
    ax.set_title("A new hospital joins the federation", loc="left", fontsize=10.5, color=INK)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Federation helps when data is scarce (10-hospital ward-mixture partition, 5 seeds)", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    save(fig, "fig6_gain_and_new_hospital")

with open(OUT / "figure_data.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["figure_group", "series", "metric", "value", "spread"])
    w.writerows(rows_csv)
print("wrote figure_data.csv")
