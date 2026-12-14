# Data-level sweep, rate + rule split, shift25 at five levels, and the paper rewrite (2026-12-14)

**Status of these runs: exploratory.** The full-data comparisons (nb16/17) and shift25 at 3% (`2026-11-26-inversion-lowdata-preregistration.md`) were pre-registered. The sweep below (era 5x2 and org10 at 10/5/3/1/0.3%, the rate + rule split, shift25 at five levels, and the extra seeds) was decided in conversation and run without a dated pre-registration. The paper says so. Do not describe it as pre-registered.

Setup common to all: 10 hospitals (Louvain: 3), 8 rounds x 4 local epochs, hidden 128, fine-tune of 8 epochs for every personalized arm and FedAvg+FT, local-only up to 40 epochs (best epoch on validation, so FedAvg+FT at 32+8 and local-only get the same number of epochs), metric = unweighted mean over hospitals of test macro-F1 with per-hospital validation-selected cutoffs (`federated/budget.py`: `local_upto`, `finetune_score`), T = 0.5, seeds 42-44 (shift25 at 10/3/1% also 45-46). Apple M2 CPU. A data level keeps a fraction of each hospital's train/validation patients (at least 2) and all of its test patients.

## 1. Sweep table (gain = mean paired difference; in brackets: positive seeds / seeds, p)

| Split | Data | FedAvg+FT | Fed. - local | Topology - FT | Label - FT | Label - shuffled | Oracle - FT |
|---|---|---|---|---|---|---|---|
| Era (5x2) | 10% | 0.7028 | +0.0056 (3/3, p=0.13) | -0.0006 (1/3, p=0.35) | +0.0000 (1/3, p=0.99) | +0.0013 (2/3, p=0.31) | -0.0001 (1/3, p=0.95) |
| Era (5x2) | 5% | 0.6974 | +0.0093 (3/3, p=0.04) | +0.0003 (2/3, p=0.48) | +0.0005 (2/3, p=0.40) | +0.0004 (2/3, p=0.65) | -0.0010 (2/3, p=0.62) |
| Era (5x2) | 3% | 0.6882 | +0.0131 (3/3, p=0.02) | -0.0002 (2/3, p=0.90) | -0.0008 (1/3, p=0.41) | -0.0000 (2/3, p=0.97) | -0.0031 (0/3, p=0.04) |
| Era (5x2) | 1% | 0.6556 | +0.0263 (3/3, p=0.07) | -0.0048 (0/3, p=0.07) | -0.0021 (0/3, p=0.11) | +0.0018 (2/3, p=0.36) | -0.0065 (0/3, p=0.07) |
| Era (5x2) | 0.3% | 0.6013 | +0.0163 (3/3, p=0.02) | -0.0006 (1/3, p=0.85) | +0.0030 (2/3, p=0.35) | +0.0050 (3/3, p=0.22) | +0.0014 (2/3, p=0.78) |
| Organism (10) | 10% | 0.7522 | -0.0012 (1/3, p=0.60) | +0.0009 (2/3, p=0.37) | +0.0008 (2/3, p=0.53) | +0.0011 (3/3, p=0.10) | - |
| Organism (10) | 5% | 0.7415 | +0.0043 (3/3, p=0.09) | +0.0014 (3/3, p=0.08) | +0.0018 (3/3, p=0.30) | -0.0005 (1/3, p=0.83) | - |
| Organism (10) | 3% | 0.7269 | +0.0093 (3/3, p=0.05) | +0.0029 (3/3, p=0.11) | +0.0029 (3/3, p=0.11) | +0.0011 (2/3, p=0.54) | - |
| Organism (10) | 1% | 0.7024 | +0.0206 (3/3, p=0.01) | +0.0029 (2/3, p=0.28) | -0.0019 (1/3, p=0.59) | -0.0025 (2/3, p=0.61) | - |
| Organism (10) | 0.3% | 0.6619 | +0.0546 (3/3, p=0.12) | -0.0052 (1/3, p=0.35) | -0.0033 (2/3, p=0.56) | +0.0016 (2/3, p=0.72) | - |
| Rate + rule (artificial) | 10% | 0.7114 | +0.0027 (2/3, p=0.22) | +0.0015 (2/3, p=0.23) | +0.0015 (3/3, p=0.02) | +0.0019 (2/3, p=0.22) | +0.0018 (3/3, p=0.16) |
| Rate + rule (artificial) | 5% | 0.7078 | +0.0010 (3/3, p=0.22) | +0.0000 (1/3, p=0.99) | +0.0009 (2/3, p=0.60) | +0.0011 (3/3, p=0.04) | +0.0012 (2/3, p=0.41) |
| Rate + rule (artificial) | 3% | 0.7011 | +0.0082 (3/3, p=0.14) | -0.0016 (1/3, p=0.30) | +0.0007 (1/3, p=0.56) | +0.0017 (3/3, p=0.29) | +0.0007 (2/3, p=0.46) |
| Rate + rule (artificial) | 1% | 0.6860 | +0.0143 (3/3, p=0.08) | -0.0053 (0/3, p=0.26) | -0.0041 (1/3, p=0.35) | -0.0009 (2/3, p=0.81) | -0.0030 (1/3, p=0.45) |
| Rate + rule (artificial) | 0.3% | 0.6502 | +0.0066 (3/3, p=0.11) | -0.0041 (1/3, p=0.29) | +0.0007 (2/3, p=0.61) | +0.0002 (1/3, p=0.91) | -0.0009 (1/3, p=0.76) |
| Label inversion shift25 (artificial) | 10% | 0.7673 | -0.0021 (1/5, p=0.64) | +0.0045 (5/5, p=0.00) | +0.0064 (5/5, p=0.00) | +0.0061 (5/5, p=0.00) | +0.0089 (5/5, p=0.00) |
| Label inversion shift25 (artificial) | 5% | 0.7627 | -0.0014 (1/3, p=0.70) | +0.0017 (3/3, p=0.28) | +0.0035 (3/3, p=0.13) | +0.0050 (3/3, p=0.03) | +0.0074 (3/3, p=0.08) |
| Label inversion shift25 (artificial) | 3% | 0.7536 | -0.0033 (1/5, p=0.44) | +0.0051 (5/5, p=0.02) | +0.0091 (5/5, p=0.02) | +0.0096 (5/5, p=0.01) | +0.0106 (5/5, p=0.01) |
| Label inversion shift25 (artificial) | 1% | 0.7358 | +0.0003 (3/5, p=0.88) | +0.0058 (5/5, p=0.03) | +0.0040 (4/5, p=0.28) | +0.0075 (4/5, p=0.13) | +0.0076 (5/5, p=0.04) |
| Label inversion shift25 (artificial) | 0.3% | 0.7082 | +0.0307 (2/3, p=0.38) | +0.0017 (3/3, p=0.28) | +0.0045 (3/3, p=0.16) | +0.0069 (3/3, p=0.16) | +0.0016 (2/3, p=0.78) |

Reading: federation over equally trained local-only grows as data shrink on the natural splits. Topology and label fingerprints do not beat FedAvg+FT on the natural splits or on the rate + rule split. On shift25 both fingerprints beat FedAvg+FT at every level, the label fingerprint beats its shuffled control (p<=0.03 at 10/5/3%), topology is more reliable than the label fingerprint at 1%, and 0.3% is noise (one local-only seed collapsed). SimFT was not run below 0.5% (nothing to select on) and never beat FedAvg+FT.

Raw files: `results/amr_lowdata_all_<split>_f<pct>.json` (era5x2, org10, ward10, louvain3; `f003m` = 0.3%), `results/amr_rate_rule_f<per-mille>.json`, `results/amr_shift25_low_f<per-mille>.json` and `..._s45-46_f...json` (extra seeds, merged by the report). Scripts: `scripts/2026-11-23-lowdata-all-methods.py`, `scripts/2026-11-24-rate-and-rule-split.py`, `scripts/2026-11-24-shift50-lowdata.py` (despite the name it takes `shift25|shift50`; only shift25 was run; `report shift25`).

## 2. Rate + rule split (artificial, notebook 27)

10 equal hospitals in 2 groups by hash of the patient id. Antibiotics are split at random into four equal sets: A (group 0 susceptible to resistant with probability 0.30, group 1 resistant to susceptible 0.50), B (reverse), C (labels inverted in group 1), D (untouched), with per-hospital jitter. The resistant rate differs 5-9x across hospitals on A-C (D: 1.1x). The oracle gains at most +0.0018 (10%) and is negative from 1%. The rate part is random label noise that the model cannot predict from features, so this split mostly tests rate differences. The older pair-rate split (`2026-11-25-pair-rate-lowdata-preregistration.md`) agrees: oracle -0.0027 at 3%, +0.0005 at full data.

## 3. Full-data natural splits (final protocol, 5 seeds, validation-selected macro-F1, 32 epochs)

| Method | Org10 F1 (std) | Org10 worst | Louvain F1 (std) | Louvain worst |
|---|---|---|---|---|
| Local-only (32 ep.) | 0.7220 (0.0040) | 0.6959 | 0.7085 (0.0050) | 0.7021 |
| FedAvg | 0.7257 (0.0027) | 0.7017 | 0.7098 (0.0042) | 0.7052 |
| FedAvg + FT (32+8) | 0.7308 (0.0029) | 0.7068 | 0.7156 (0.0047) | 0.7103 |
| FedProx | 0.7245 (0.0029) | 0.7006 | 0.7094 (0.0041) | 0.7045 |
| FedMedian | 0.7229 (0.0023) | 0.6986 | 0.7095 (0.0038) | 0.7044 |
| Uniform | 0.7228 (0.0025) | 0.6988 | 0.7094 (0.0031) | 0.7043 |
| Topology | 0.7268 (0.0031) | 0.7027 | 0.7119 (0.0041) | 0.7066 |
| Topology, shuffled | 0.7265 (0.0021) | 0.7022 | 0.7118 (0.0044) | 0.7066 |

Topology = v3 (T=0.25 on org10, T=0.5 on Louvain, chosen on validation). Against local-only at an equal 40 epochs FedAvg+FT is +0.0003 [-0.0021, +0.0027] (org10) and -0.0012 [-0.0034, +0.0011] (Louvain), both ties (`2026-11-30-budget-matched-results.md`). FedMedian minus FedAvg is -0.0029 [-0.0041, -0.0017] on org10 and -0.0003 on Louvain.

## 4. Other numbers quoted in the paper (all from `results/`)

- shift25 at 3%, 5 seeds (`amr_inversion_f030.json`): oracle +0.0106, label +0.0090, topology +0.0050, topology over its shuffled control +0.0045 [+0.0002, +0.0087]; SimFT +0.0009, FedAMP-style -0.0005, FedGTA(0.65) -0.0020, FedGTA(median) +0.0073 [+0.0017, +0.0130]; topology reduced to the history prior alone +0.0108.
- Full-data inversion (`amr_inversion_full.json`): oracle +0.0075, label +0.0058 (control +0.0005), topology +0.0037.
- Rule-only split (`amr_rule_f030.json`): oracle +0.0069, label +0.0060 (over control +0.0057 [+0.0006, +0.0108]), topology +0.0020 (over control +0.0003 [-0.0017, +0.0023]).
- Per-hospital (org10 at 3%, 3 seeds): 8 of 10 hospitals gain from FedAvg+FT over validation-selected local; H5 +0.025, H6 +0.021, H4 +0.019; H0 and H9 -0.001.

## 5. Things that went wrong (so the next person does not repeat them)

- Background runs died silently several times (no traceback). Start with `caffeinate -dimsu` and re-run the same command; every arm and seed is checkpointed (`_partial`), so a restart resumes. A SimFT run on org10 at 5% hung for hours at about 1% CPU with 2 of 3 seeds saved: kill it and restart.
- `run_part` skips arms already saved, so extra seeds cannot be appended to a finished file; they go to a separate `_s45-46` file and the report merges them.
- Run one experiment at a time (shared temp folder).
- The report in `2026-11-23-lowdata-all-methods.py` loops over FRACS (0.1, 0.03, 0.01, 0.003) only; the 5% level (`f005`) needs a one-off call. `paper/make_paper_assets.py` reads every file.
