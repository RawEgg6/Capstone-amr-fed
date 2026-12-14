# Notebook 21 Part A results — budget-matched fine-tune test (Louvain 3 hospitals, organism-10 hospitals)

**Written 2026-11-30**, from `results/amr_budget_louvain_A.json` and `results/amr_budget_org10_A.json` (seeds 42-46, local, never written up before).
Pre-registration: `2026-10-29-budget-and-era-preregistration.md`, section 2. Report: `budget_runs.part_a_report`. Primary metric: size-weighted test macro-F1, per-hospital cutoffs and round chosen on validation.
Numbers in brackets = local epochs per hospital. All differences are paired by seed, 95% t-interval, seeds above zero out of 5.

## 1. Primary comparisons and the pre-registered readings

| Comparison | Louvain | Organism-10 |
|---|---|---|
| (a) FedAvg@8 + fine-tune (40) − local-only@40 | −0.0012 [−0.0034, +0.0011], 2/5 | +0.0003 [−0.0021, +0.0027], 3/5 |
| (b) FedAvg@8 + fine-tune (40) − FedAvg@10 (40) | +0.0006 [−0.0016, +0.0028], 3/5 | −0.0003 [−0.0010, +0.0005], 1/5 |
| (c) FedAvg@24 + fine-tune (104) − local-only@104 | −0.0006 [−0.0016, +0.0003], 1/5 | −0.0038 [−0.0056, −0.0020], 0/5 |
| (d) FedAvg@24 + fine-tune (104) − FedAvg@24 (96) | +0.0017 [+0.0013, +0.0022], 5/5 | +0.0033 [+0.0025, +0.0042], 5/5 |

Readings by the rules fixed in advance:
- **(a) includes zero on both splits: "federation + fine-tune beats local-only" is withdrawn at 40 epochs.** The earlier +0.0071 / +0.0088 (notebooks 16/17) compared FedAvg + fine-tune (40 local epochs) with local-only trained for 32.
- **(b) includes zero on both splits: at 40 epochs the fine-tune advantage is explained by training budget** (FedAvg for 10 rounds, same 40 epochs, is as good).
- **(c) includes zero on Louvain and is significantly NEGATIVE on organism-10: "federation + fine-tune beats local-only" is withdrawn at 104 epochs too**; on organism-10 local-only is better by 0.0038.
- **(d) is above zero on both: fine-tuning does help beyond its extra epochs near convergence**, by +0.0017 / +0.0033.
- **Plateau rule: both comparisons remain budget-limited.** The selected FedAvg round is 24 (of 24) in 4/5 seeds on both splits, and local-only's best epoch is 104 (of 104) in most hospital-seed pairs. Nothing has converged by 104 epochs.

## 2. Secondary (size-weighted)

| Comparison | Louvain | Organism-10 |
|---|---|---|
| local@104 − local@32 | +0.0249 [+0.0227, +0.0271], 5/5 | +0.0330 [+0.0296, +0.0364], 5/5 |
| FedAvg@24 (96) − FedAvg@8 (32) | +0.0211 [+0.0193, +0.0229], 5/5 | +0.0232 [+0.0189, +0.0274], 5/5 |
| FedAvg@10 (40) − local@40 | −0.0018 [−0.0041, +0.0005], 2/5 | +0.0006 [−0.0014, +0.0026], 4/5 |
| FedAvg@24 (96) − local@104 | −0.0024 [−0.0031, −0.0016], 0/5 | −0.0071 [−0.0095, −0.0046], 0/5 |

Unweighted mean over hospitals: at 40 epochs FedAvg + fine-tune is below local-only on organism-10 (−0.0038 [−0.0044, −0.0031], 0/5) and on Louvain (−0.0033, p = 0.07); at 104 epochs it is below by −0.0080 (organism-10) and −0.0036 (Louvain), both p < 0.03.
Worst hospital: all four primary comparisons (a), (c) include zero on both splits except (d), which is above zero. Determinism check passed (FedAvg@8 from `long` equals the `ft8` run to within 0.0006).

## 3. What this means
- At full data, with the same local training budget, **federation does not beat local-only on either natural split**; given more epochs local-only is better. Local-only was under-trained at 32 epochs in notebooks 16/17, and so were all the federated arms there (8 rounds x 4 epochs = 32), which are not converged.
- **Fine-tuning's lead over FedAvg at 40 epochs is extra training; its lead near convergence is real but small** (+0.002 to +0.003).
- **Consequence for notebooks 16/17:** in those tables only FedAvg + fine-tune received the fine-tune (v3, Uniform, Topo v1, FedProx and FedMedian did not), and local-only had 32 epochs, so `v3 − FedAvg + fine-tune` (−0.0039, −0.0037) compares unequal budgets, and the like-for-like comparisons are v3 − FedAvg (+0.0011 / +0.0020) and v3 − v3-shuffled (+0.0003 / +0.0000). The fingerprint conclusion (no signal beyond the shuffled control) is unaffected; the claim that FedAvg + fine-tune is the best method is not supported at equal budget.
- The low-data runs (3%, 10%) give local-only 40 epochs and FedAvg 32 + fine-tune 8 = 40, so their federated-versus-local comparisons are matched at 40 epochs. Whether local-only is converged at 3% has not been tested (see the next pre-registration).
