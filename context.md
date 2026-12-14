# context.md — where the project stands (written 2026-12-14)

Read `AGENTS.md` first for the rules, then this file for what has been done and what is left. Branch `feat/new-splits`. Older handoff: `docs/2026-11-30-handoff.md` (still valid for setup, now superseded for status).

## 1. The project in one paragraph
Federated learning for antimicrobial-resistance prediction on ARMD (1,601,980 susceptibility tests, 67,008 patients). Hospitals are simulated by splitting one institution's patients. A heterogeneous GraphSAGE (AMR-SAGE) trains in each hospital; the server aggregates with FedAvg, FedProx, FedMedian, uniform weights, or a similarity-weighted "personalized" average whose hospital fingerprint is either graph topology (14 statistics) or a label fingerprint (cross-antibiogram). Every personalized arm is compared with FedAvg + 8-epoch fine-tune, with a shuffled copy of its own fingerprint, and with an oracle that knows the true hospital groups.

## 2. What we found (final answer to "does topology help?")
1. **Federation helps more as a hospital's data shrink.** Against local-only given the same 40 epochs the gain is about zero at 10% of each hospital's training data and +0.013 (era split) / +0.009 (organism split) at 3%, +0.026 / +0.021 at 1%. At 0.3% it is noisy.
2. **Robust baselines add nothing.** FedProx, FedMedian and uniform weights are within 0.003 of FedAvg at full data; FedAvg + fine-tune is highest, but its extra 8 epochs are a budget effect (against equal-epoch local-only it is a tie at full data).
3. **Similarity weighting does not beat FedAvg + fine-tune on natural splits (era 5x2, organism 10, Louvain) or on resistance-rate differences (rate + rule split, pair-rate split).** The oracle does not either. At 1% and below the topology fingerprint is sometimes slightly worse (down to -0.005).
4. **It helps only under conflicting labelling rules** (artificial label inversion, `shift25`): both fingerprints beat FedAvg + FT and their shuffled controls at 3% data (label +0.0091, topology +0.0051, oracle +0.0106, five seeds, p <= 0.02); the effect is small and fades at 0.3%. The topology fingerprint's signal comes from one feature (the mean history prior), not graph shape.
Full tables: `docs/2026-12-14-sweep-rate-rule-shift25-results.md`.

## 3. Status of each piece
| Piece | State |
|---|---|
| Experiments | all finished; nothing is running |
| Results | `results/*.json` are committed as they are (ARMD ids are anonymous; team decision 2026-12-14). `results_archive/` is the older sanitized copy |
| Paper | `paper/main.tex` (IEEEtran 11pt) rewritten on the user's original structure; compiles to ~8 pages, the user wants 6 (open: what to cut) |
| Overleaf | the user pastes files by hand (see section 6); project "Capstone_1.0" |
| Docs | this file, `docs/2026-12-14-sweep-rate-rule-shift25-results.md`, AGENTS.md updated |
| Not pre-registered | the data-level sweep and the rate + rule split are exploratory; the paper says so |

## 4. How to reproduce / where things are
- Setup: see `docs/2026-11-30-handoff.md` section 0 (clone, Python 3.13 venv, `pip install -e .`, `ARMD_DIR`). Raw results are in `results/` now; no restore step is needed.
- Scripts added this period: `scripts/2026-11-23-lowdata-all-methods.py` (every method on four splits at 10/3/1/0.3%, plus a 5% run for era5x2/org10), `scripts/2026-11-24-rate-and-rule-split.py` (split C), `scripts/2026-11-24-shift50-lowdata.py` (`run shift25 [fracs|-] [seeds]`, `report shift25`; the name is historical), `scripts/2026-11-23-*fingerprint*.py` (offline).
- Notebooks: 24 (era 5x2 low data, Colab), 25 (demo, results only), 26 (demo, small live training), 27 (rate + rule split, Mac).
- Code change: `src/amr_fed/federated/task.py` accepts `AMR_DEVICE=mps` (works but slower and numerically different; keep CPU).
- Run rules: one run at a time, `caffeinate -dimsu`, every arm/seed is checkpointed so re-running the same command resumes. Silent deaths and a hung SimFT run happened; see the "things that went wrong" list in the results doc.

## 5. The paper
- Build: `cd paper && tectonic main.tex`. Figure/tables are generated from `results/` by `.venv/bin/python paper/make_paper_assets.py` (writes `paper/fig/scarcity.pdf`, `table1.tex`, `table_full.tex`, `table_hosp.tex`, `numbers*.json`). Nothing in them is typed by hand.
- The user's rules for the paper: keep the title, authors, keywords, section and subsection headings, formatting and the flowchart; change content and references. Methodology was edited only on eight points the user approved (three node types, logit decoder, 40-epoch local-only, aggregation list without pooled/FedTrimmedAvg, topology paragraph, validation-selected metric replacing best-round F1, all runs on Apple M2 CPU, seeds 42-44). "Privacy-preserving" stays (the user verified it); the privacy item was removed from Future Work. "Pooled Model and Minority Hospitals" became "Minority Hospitals".
- Backups: `paper/main_original_user_2026-12-14.tex.bak` (the user's original), `main_8page_2026-12-14.tex.bak` (an earlier full rewrite with a different structure).
- Open: reach 6 pages (candidates: flowchart figure, per-hospital table, parts of Methods, some references); confirm the software versions (taken from the current environment); the EDAS issues from 2026-11-21 (author-list mismatch, 11 pt font) are the user's.

## 6. Putting the paper on Overleaf
Create a folder `fig` in the project; upload `paper/fig/scarcity.pdf`, `table1.tex`, `table_full.tex`, `table_hosp.tex` into it; upload `paper/main.tex` over the existing one; keep `methology_flowchart.png`; recompile. `references.bib` in the project is unused (references are inline).

## 7. How the user likes to work
Short, plain answers with a human-language example when they ask for an explanation; no option menus; say what a result means in numbers; check the transcript, docs and `results/` before saying something was not done; commit and push together; Colab notebooks are pushed immediately; do not recompile or edit the paper until experiments are done (done now). Do not describe exploratory runs as pre-registered. Do not claim more than the data show (see the do-not-claim list in AGENTS.md).

## 8. Open questions
- Which content to cut for 6 pages.
- Whether to run `shift50`/`shift100` at low data for a dose-response figure (not needed for the paper as written).
- Whether to add AdaFGL / FedStar / FedSSP / Ditto (not run; they target benchmark graph tasks).
