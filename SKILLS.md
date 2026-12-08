# SKILLS.md

Repeatable tasks in this repository.

## Evaluate a new embedder

1. Add a recipe under `embedders:` in `configs/train.yml` (only the keys that differ from `base`).
2. `uv run fap train --only <name>`, then add the name to `CANDIDATES` in `src/fap/lab/evaluate.py`.
3. `uv run fap calibrate && uv run fap dev`. The release table shows whether it passes the budget, the
   aggregate non-inferiority test and the per-cohort regression test, and why not.
4. Write the experiment up in the README template's findings only if it changes a decision.

## Investigate a cohort regression

1. In `results/dev.json`, `releases.<candidate>.cohort_diffs` gives each cohort's FNMR change with a 99%
   interval. Start with the cohorts whose lower bound is above zero.
2. Look at the failures: render that cohort's selfies with their scores and check capture conditions (low light,
   blur, yaw) in the dataset fields. Decide whether it is data (coverage), augmentation or capacity.
3. Fix the cause, retrain, and re-run the gate. Do not lower the cohort's threshold to hide it.

## Add an attack type

1. Add its renderer to `faces.attack` and its ranges to `configs/world.yml` under `attacks:`.
2. Decide whether it is trained on. If not, it belongs with `mask`: evaluation, monitoring and red-team only.
3. Extend `redteam.sweep` with the attacker's dial for it, so its failure boundary is measured.

## Change an operating point

Only from dev results, before a held-out run: change `configs/policy.yml`, `fap calibrate`, `fap dev`, check the
claims still describe the dev numbers, `fap readme`, commit everything together.
