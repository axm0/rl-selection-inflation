# Re-run log

What was regenerated from the scripts of this repository, when, and how the output compared with the saved
output. All runs were made on the laptop named in `reproducing.md`, with the pinned environment, one script at a time. JSON
files were compared value for value and logs line for line after removing run times. The saved result files are
the originals: after each comparison they were left as they were.

| Date | What was run | Result |
|---|---|---|
| 2026-12-24 | These scripts, after all scripts were given portable paths (`pilots/_paths.py`): `rl2_files.py`, `rev6_units.py`, `rev6_predict.py`, `rev6_reporting.py`, `rev6_seeds_crossed.py`, `paper3_rl3_summary.py`, `rev5_regret.py`, `rev5_truth_noise.py`, `rev7_gap8_digest.py`, `rev7_gap7.py`, `rev7_seedcost.py`, `rev8_pairs.py` (three runs), `rev8_null.py` (two), `rev8_tables.py`, `rev8_digest.py`, `rev8b_ties.py` (two), `rev9_ties_rl1b.py`, `rev9_rankings.py`, `rev9_baselines.py`, `rev9_hier7.py`; of the second implementation `a5_load.py`, `a5_ab.py` (three), `a5_ab_sum.py` (two), `a5_rl2_precise.py`, `a5_half.py` (two), `a5_half_sum.py`, `a5_f.py` (two), `a5_gh.py` (four), `a5_gh_sum.py`, `a5_extra.py`; of the third `a6_b_sum.py`, `a6_cd_sum.py`, `a6_nd_sum.py`; the figure scripts `make_figures_v4.py` and `rev8_figures.py` | Every output identical to the saved one (figures: PNG files byte-identical, PDF files identical apart from the creation date) |
| 2026-12-24 | `rev5_units.py`, `rev5_budgets.py` | Identical for ARLBench, Risk-Aware ARLBench and TaskSet. Their HPO-RL-Bench blocks differ, because `hporl_v3.json` was overwritten after the saved runs. The paper does not use those blocks |
| 2026-12-24 | `third_implementation/a6_pairs_sum.py`, `a6_a_sum.py` | `a6_pairs_sum.py`: the first 50 lines equal the saved log; the re-run prints 11 further lines, for a file that did not exist when the log was saved (kept as `a6_pairs_sum_rerun.log`). `a6_a_sum.py` had no saved log; its output is kept as `a6_a_sum_rerun.log` |
| 2026-12-25 | `seed_semantics/`: the four scripts | First saved outputs; no earlier output existed to compare with |
| 2026-12-25 and 26 | Three repeats: in two copies of the repository every Monte Carlo script was run through `pilots/rev13_seedrun.py`, which adds 977001 or 977002 to the script's seed; then `pilots/rev13_replicates.py` | `pilots/out/rev13_replicates.{json,log}` and Table A7 of the paper: how far each printed number moves between the three sets of result files |
| 2026-12-26 | End-to-end regeneration in a copy whose result folders started empty: 54 steps, every script then behind a table of the paper, in dependency order, from the raw data, HPO-RL-Bench included (`rev7_rl3_cache.py` 798 s, `hporl_v4.py` 1,312 s) | 95 result files identical to the saved ones. Four logs differ in one line, the number of workers (`rev6_predict.log`, `rev7_inflation_rl12.log`, `rev7_inflation_rl3.log`, `rev7_narrow.log`). `rev5_dependence.json` differs in 27 values, all sign counts for HPO-RL-Bench, which the paper does not use, and its log in three lines. `third_implementation/a6_default_RL-2_s1.json` has more keys than the saved file; every value under a common key is identical. 91 files were not regenerated, because no step writes them: earlier outputs of the first implementation, digests, `rev13_replicates.*`, the `v10_own_*` files, 21 files of the second implementation and 39 of the third, `seed_identity.log`, `seed_ties.*`. With those 91 copied in, part A of the kit passed on the regenerated tree |
| 2026-12-26 | Scripts written after that regeneration, each run once: `rev14_arlbench_exact.py`, `v12_own_checks.py` (eight parts; `onesearch` with three seeds), `rev15_coverage_split.py`. `rev13_replicates.py` again, with the present kit | Their saved outputs. `rev14_arlbench_exact.py` and `rev15_coverage_split.py` were re-run in the check below |
| 2026-12-26 | A test in a fresh copy and a fresh environment built from `env/requirements.txt` alone: the kit with and without data and with three other seeds; `data/fetch.py` against the hub; eleven analysis scripts, the figure script and the LaTeX build | Every check passed. All 65 files of the two manifests matched the hub. Every regenerated JSON file was identical to the saved one. One command failed: `rev6_units.py` could not find an earlier output that had been moved to `pilots/out/not_cited/`. Corrected, see below |
| 2026-12-26 | The same test again after the corrections | Every check passed |

Never re-run from this repository: `rev5_reliability.py`, `a6_ab.py`, `a6_cd.py`, `a6_e.py`, and the producers of
earlier outputs (`arl_v2.py`, `arl_rep50.py`, `arl_alloc_v2.py`, `reliability_curve.py`, `topq_crossfit.py`,
`taskset_full.py`, `hporl_v2.py`, `hporl_v3.py`, `small_search.py`, `metric_robustness.py`).

## Changes to files after their outputs were saved

- **Portable paths (2026-12-24).** Every script got a one-line header that imports `pilots/_paths.py`, and its
  data paths read `$DATA_DIR`. Nothing else was changed then; the re-runs of the first three rows above followed.
- **Files moved.** 31 result files that no number of the paper comes from were moved from `pilots/out/` to
  `pilots/out/not_cited/` (16 on 2026-12-25, 15 on 2026-12-26). Nothing was changed in them. Four of them, and the two scripts that
  wrote them, were later left out of this repository.
- **Wording (2026-12-26).** Comments and docstrings were reworded: run commands, labels of earlier drafts and
  references to files that are not in the repository. In eleven scripts, messages that the script only prints to
  its log were reworded too: `rev5_fresh_seeds.py`, `rev5_reliability.py`, `rev5_truth_noise.py`, `rev5_units.py`,
  `rev6_predict.py`, `rev6_seeds_crossed.py`, `rev6_units.py`, `rev7_gap7.py`, `rev7_gap8_estimators.py`,
  `rev8_digest.py`, `rev12_holm.py`. A re-run of one of these prints those lines with the
  new words, so its log differs from the saved log in them; no number and no JSON key is affected. The saved result
  files were not edited. Scripts whose log the kit reads, and every string that is a key of a result file, were
  left as they were, which is why a few logs and keys still say "the draft's" or `paper_v9`.
- **Three reads (2026-12-26).** `rev6_units.py`, `rev5_dependence.py` and `rev8_digest.py` each read one earlier
  output that had been moved to `pilots/out/not_cited/`; they now look there when the file is not in `pilots/out/`.
- **One saved file replaced (2026-12-27).** `v12_own_checks_onesearch.json` should hold the run with seed 1 but was a
  copy of the seed 3 run. It was regenerated with seed 1. The file is only a cross-check, and no number in the paper changed.
- **Missing data (2026-12-27).** Scripts that need the datasets now stop with a message when they are missing. Before, some
  overwrote their saved output first.
- **Labels (2026-12-29).** Some labels in scripts, saved logs and JSON keys were renamed. In the second and third
  implementations "here" is that implementation and "main" is the first one. No number changed.
- **Other (2026-12-26).** `pilots/rl4_brax.py` reads the Brax file from `$DATA_DIR/brax/`. `data/fetch.py` has the
  option `--raw`, with `data/MANIFEST.rl2raw.sha256`. New: `pilots/table1_counts.py` and
  `reproduce_main_table.py`, which print and save nothing of their own. The figure scripts of the paper are in
  `paper1/figures/paper/`; the figures they draw are byte-identical (PNG) to those in the paper.
