# Pre-registration — five follow-up tests (rule-only split, literature baselines, fingerprint ablation, low-data budget control, full-data artificial splits)

**Recorded 2026-11-30, BEFORE any of these runs.** All on the Mac (Apple M2, CPU), seeds 42-46 unless stated, 8 rounds x 4 local epochs, hidden 128, every arm gets the same 8-epoch fine-tune, unweighted mean test macro-F1 over hospitals after
the fine-tune (own validation cutoff), paired by seed, 95% t-interval. Changes after seeing results are dated iterations in section 7. Code: `scripts/2026-11-30-new-tests.py`, `federated/pfl_baselines.py`, `shift_runs.rule_df`.

## 1. Why
`2026-11-26-inversion-lowdata-preregistration.md`: on the era-based inversion split both fingerprints beat FedAvg+FT and their shuffled controls; the topology fingerprint's expectation (fail) was wrong, but the two eras also differ in case mix, so the
topology result cannot be attributed to the labelling rule. `2026-11-30-budget-matched-results.md`: at equal training budget federation does not beat local-only on the natural splits. These tests close the gaps listed after that.

## 2. Test A — rule-only split (`rule25`, 3% data)
Ten hospitals = two groups of five, assigned by a HASH of the patient id (same organisms, drugs and case mix in both groups); in group 1 the labels of a fixed random 25% of antibiotics are inverted. Same oracle gate and fingerprint rules as the inversion test:
gate = `oracle+ft - fedavg+ft` interval above 0 (else stop); a fingerprint works only if its gain over FedAvg+FT and over its shuffled control are both above 0. Arms: fedavg, oracle; then v3_ab, v3_ab_shuffled, v3_topo, v3_topo_shuffled.
**Expectations:** the gate passes (rule conflict is the same, at a similar size); the label fingerprint works. The default topology fingerprint does NOT beat its shuffled control: offline (no training, `scripts/2026-11-30-fingerprint-ablation-offline.py`) it puts only
0.34 of its weight on the own group here (0.55 on the era split), because the groups no longer differ in structure.
**Caveat written in advance:** two of the topology fingerprint's features (homophily, history prior rate) are computed from labels, so it is not label-free; offline, the history prior alone puts 0.76 of the weight on the own group on BOTH splits.

## 3. Test B — literature baselines (3% data; on `shift25`, `rule25` (if its gate passes) and, with seeds 42-44, on the organism-10 and Louvain splits)
Arms, all through the same personalized pipeline and fine-tune:
- `simft`: function-space similarity (a FedFomo-style cross-evaluation; `simft.py`, already in the repository, tau 0.5, self floor 0.25).
- `fedamp`: HeurFedAMP weights (`pfl_baselines.fedamp_weights`, eq. 8 of arXiv 2007.03797): self weight 0.5, sigma 10, cosine similarity of flattened parameters, plus the paper's proximal pull toward the personalized model (mu 0.01). Self weight, sigma and mu are NOT tuned.
- `fedgta`: FedGTA adapted (`pfl_baselines`, from the official code `github.com/xkLi-Allen/FedGTA`): organism-antibiotic pair nodes, label propagation 5 steps, 13 origin moments, degree-weighted entropy confidence, accept hospitals with cosine > 0.65 (the published default), average by confidence.
- `fedgta_med`: the same with the acceptance threshold set to the median similarity of the round (not tuned; a variant that does not depend on the scale of the similarities).
Not run: AdaFGL, FedStar, FedSSP (adaptive propagation over a homogeneous graph, structural encoders and spectral components that have no counterpart in a patient-organism-antibiotic link-prediction model; adapting them would be a new method, not a baseline). Ditto and FedAMP's exact (Euclidean) variant were not run either.
**Rule:** a baseline works at a split if its gain over FedAvg+FT has an interval above 0. Also reported against `v3_ab` and the oracle.
**Expectations:** `fedamp` ties FedAvg+FT (parameter similarity is a weak signal, see `simft.py`); `fedgta` at 0.65 accepts almost every hospital (moments of label distributions have cosine near 1), so it behaves like confidence-weighted FedAvg and ties FedAvg+FT; `fedgta_med` and `simft` gain on `shift25`; on the natural splits none of them beats FedAvg+FT.

## 4. Test C — feature ablation of the topology fingerprint
Offline (done first, no training): share of weight on the own group for the default feature set, each feature dropped alone, each alone, and a label-free set (`results/fingerprint_ablation_offline.csv`). Trained (3%, `shift25` and `rule25`):
`v3_topo_labelfree` (default minus homophily and history prior) and `v3_topo_histonly` (history prior only). Controls: the default `v3_topo` and its shuffled copy. **Expectations from the offline table:** `histonly` is as good as `v3_ab` on both splits;
`labelfree` gains on `shift25` (case-mix) but not on `rule25`. **Rule:** a variant works if its gain over FedAvg+FT has an interval above 0; compared with the default `v3_topo` by paired difference.

## 5. Test D — budget control at low data (3%; organism-10 and Louvain; seeds 42-46)
The `long` and `ft8` runs of notebook 21 Part A at `train_frac = 0.03` (`budget_runs.PART_A_ARMS`), and the same four readings (a)-(d) and plateau rule as in `2026-10-29-budget-and-era-preregistration.md` section 2. It asks whether the low-data federated-versus-local gaps survive when local-only is trained as long as FedAvg + fine-tune plus extra rounds.
**Expectation:** federation's advantage at 3% is larger than at full data because local models are data-limited, but local-only is still improving at 40 epochs, so (c) will be smaller than (a).

## 6. Test E — full data on the artificial splits (all seeds 42-46)
- `shift25`: fedavg, oracle, v3_ab, v3_ab_shuffled, v3_topo, v3_topo_shuffled at `train_frac = 1`, same gate and fingerprint rules. The three-seed full-data run (`amr_shift_shift25_S.json`: fedavg, v3_ab, oracle) is reused for seeds 42-44; seeds 45-46 and the other arms are new.
- pair-rate split (`2026-11-24-pair-rate-split.py`, flip mode): fedavg and oracle at full data; the gate decides whether anything else is run.
**Expectations:** the inversion gate passes (earlier +0.0074 at 3 seeds) and both fingerprints beat their controls by less than at 3%; the pair-rate gate fails again.

## 7. Iterations (append below, dated)

### 2026-11-30 — addition before any run: a second FedAMP setting
Smoke test (1% data, 1 seed): with sigma = 10 the cosine similarities of the hospitals' parameters are so close to 1 that `fedamp` gives every neighbour the same weight (0.056 each, self 0.5), i.e. it is equal-neighbour averaging, not attention.
To give the method a fair chance we add `fedamp_s100` (sigma = 100, everything else unchanged), registered now, before any run, and report both settings. Neither is tuned on test data. Expectation: `fedamp_s100` still ties FedAvg+FT on the natural splits; on `shift25` it may gain a little if parameter cosine separates the groups.
