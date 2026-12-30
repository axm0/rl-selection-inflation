# Outputs that no number in the paper comes from

Earlier outputs, kept apart so that the files left in `pilots/out/` are the ones the paper rests on.
`verify/verify_paper.py` reads none of them.
Scripts in this repository still read the files below at their old paths when re-run; copy them back first
(`rev6_units.py`, `rev5_dependence.py` and `rev8_digest.py` look here by themselves):

    cp pilots/out/not_cited/*.json pilots/out/not_cited/*.csv pilots/out/

| File | Written by | Read, when re-run, by |
|---|---|---|
| `arl_v2.json` | `arl_v2.py` | `rev5_budgets.py`, `rev5_truth_noise.py`, `rev5_units.py` |
| `arl_alloc_v2.{json,log}` | `arl_alloc_v2.py` | `rev5_budgets.py`, `rev5_truth_noise.py` |
| `arl_rep50.{json,log}` | `arl_rep50.py` | `rev5_budgets.py`, `rev5_truth_noise.py`, `rev5_units.py` |
| `arl_shrink_v2.{json,log}` | `arl_shrink_v2.py` | `rev5_fresh_seeds.py` when run as a script |
| `hporl_v3.json` | `hporl_v3.py` | `rev5_budgets.py`, `rev5_reliability.py`, `rev5_units.py`; `rev5_dependence.py`, which finds it here |
| `metric_robustness.{json,log}` | `metric_robustness.py` | `rev5_truth_noise.py` |
| `small_search.{json,log}` | `small_search.py` | `rev5_units.py` |
| `taskset_full.json` | `taskset_full.py` | `rev5_units.py` |
| `topq_crossfit.csv` | `topq_crossfit.py` | `rev5_reliability.py`, `rev5_units.py` |
| `rev8_check.{json,log}` | `rev8_check.py`, a second kernel for Section 5 run on RL-2 | `rev8_digest.py`, which finds it here |
| `rev5_budgets.{json,log}` | `rev5_budgets.py` | `paper1/figures/v4/make_figures_v4.py` for a figure the paper does not use (`rev5_dependence.py` and `rev5_specification.py` import the script, not its output) |
| `rev5_regret.{json,log}` | `rev5_regret.py` | `rev5_truth_noise.py` |
| `rev5_truth_noise.{json,log}` | `rev5_truth_noise.py` | none |
| `rev5_units.{json,log}` | `rev5_units.py` | `rev6_units.py`, which prints its medians beside its own and finds the file here |
| `rev5_reliability.{json,log}`, `reliability_curve.csv` | `rev5_reliability.py`, `reliability_curve.py` | `rev5_units.py`, `rev5_specification.py`, `topq_crossfit.py`; `make_figures_v4.py` for two figures the paper does not use |

Those scripts print the earlier values beside their own. Only the RL-3 blocks of `rev5_budgets.py`,
`rev5_dependence.py` and `rev5_units.py`, which the paper does not use, are computed from one of them
(`hporl_v3.json`).
`rev5_regret`, `rev5_truth_noise`, `rev5_units` and `rev5_budgets` are earlier computations
and their comparison with the present ones; the paper does not quote that comparison. The figure script
`paper1/figures/paper/make_figures.py` calls only the functions of `make_figures_v4.py` that draw the paper's
figures and needs none of these files. Message lines of some of the scripts above were reworded after their logs
were saved (`docs/rerun_log.md`), so a re-run prints those lines differently.
