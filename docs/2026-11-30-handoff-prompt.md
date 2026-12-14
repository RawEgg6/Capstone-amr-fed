# First message for a new Claude session (paste it as-is)

```
You are continuing a research project from a previous Claude Code session. Work on branch feat/new-splits of https://github.com/RawEgg6/Capstone-amr-fed (topology-aware federated learning for antimicrobial-resistance prediction on the ARMD dataset).

Do this first, before anything else:
1. Clone the repo if needed and check out feat/new-splits. Read AGENTS.md, then docs/2026-11-30-handoff.md in full. The handoff is the source of truth for what was done, what was found, what is unfinished, and what I want next.
2. Run `python scripts/export_results.py restore` to rebuild results/*.json from results_archive/ (the raw results are not in git because they contain patient ids).
3. The ARMD data is not in git. If it is available on this machine, set ARMD_DIR to its folder and run `pip install -e .`. If it is not, do not try to train: you can still read results, write docs and revise the paper.

How I want you to work:
- Keep answers short and direct, in plain language. Explain with an example if I ask for an explanation. No option menus unless I ask.
- After every git commit, push immediately to feat/new-splits.
- Before saying something was not done, or redoing it, search docs/, results/ and the handoff for work that already exists.
- Pre-register new experiments (a dated doc with expectations written down) before running them, and append dated results afterwards. Do not rescue a null result silently.
- Run only one training job at a time (they share a temp folder). If a run fails with "Segmentation fault: 11" at start-up, just re-run it. Runs are resume-safe per seed.
- Do NOT edit or recompile paper/main.tex until all experiments are finished. Then make all the paper changes in one pass (the list is in section 4 of the handoff).
- Skip: more seeds (5 is fine), the privacy analysis, and the Gaza reference fix.

Your first task: tell me in 5 lines or fewer what state the project is in and what you are about to do, then resume the unfinished runs in the order given in section 3 of the handoff (rule-only gate, full-data inversion, full-data pair-rate gate), writing up each result in the docs as it finishes.
```
