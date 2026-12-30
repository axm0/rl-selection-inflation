# Reproducing each table and figure

The short version is in the top-level README. This page has the full list: which script makes which table, how long it
takes and what data it needs. Times are from one laptop (Apple M4 Max, 128 GB of memory, no GPU).

## Names used in the files

The paper calls the three datasets by their public names. The scripts and
result files use shorter labels.

| In the files | In the paper |
|---|---|
| `RL-1` | ARLBench |
| `RL-2` | Risk-Aware ARLBench |
| `RL-3` | HPO-RL-Bench (Appendix C only) |
| `RL-1b` | ARLBench with the seed split that leaves fresh seeds (6 search-side and 4 held-out seeds) |
| `RL-4` | the Brax SAC sweep; the paper does not use it |
| collection | dataset |
| landscape | one algorithm-environment combination: a table of configurations by seeds |
| truth | held-out mean |
| naive | search-time score |
| cell | search size (best of k on n seeds) |
| layout | seed split |
| flagged | zero-error-bar (a landscape in which many winners have identical selection seeds) |
| twins | normal simulations |
| favoured | the winner of the larger search |
| gap | the difference between the search-time score and the held-out mean, or, as a unit, the distance from the median to the 95th percentile of the held-out means |

Comments and saved logs were written while the paper was drafted, so a table or section number in them can be that of
an earlier draft. The command table below is the one to trust.

## Data

Nothing is bundled. Licences are in `THIRD_PARTY.md`. All files were downloaded on 2026-12-24.

| Dataset | Source (Hugging Face dataset) | Revision | Files | Needed for |
|---|---|---|---|---|
| ARLBench landscapes (`RL-1`) | `autorl-org/arlbench` | `b23ab1c4ccbd9a7366561a3de4c61ceca6f8a13c` | `landscapes/*.csv`, 42 files, 109 MB; hashes in `data/MANIFEST.rl1.sha256` | everything |
| Risk-Aware ARLBench (`RL-2`) | `autorl-org/Risk-aware_ARLbench` | `1fc86f3d8c71f0b71a70989805ccba9391cf7542` | `dataset/*.csv`, 22 files, 6.8 MB, and `README.md`; hashes in `data/MANIFEST.rl2.sha256` | everything |
| Risk-Aware ARLBench, raw files | the same repository and revision | the same | `dataset_raw/*.csv`, 22 files, 7.0 MB; hashes in `data/MANIFEST.rl2raw.sha256` | `rev13_restored.py`; the last block of `seed_semantics/seed_ties_perm.py` |
| HPO-RL-Bench (`RL-3`) | `gresashala/HPO-RL-Bench-data` | `82be25c97b2fe7f4af4557cb13f7cceee4b96413` | `data_hpo_rl_bench/`, about 80 GB on disk (84.3 GB on its hub page); no manifest | `rev7_rl3_cache.py`, `hporl_v4.py`, `rev5_units.py` |
| TaskSet | no download record (see Limits) | none | 1,162 `.npz` files and `tasks.json`, 8.9 GB; hashes of the `.npz` files in `data/MANIFEST.taskset.sha256` | `rev5_units.py` only; the paper does not use it |
| Brax SAC sweep | `google/brax` on GitHub, `datasets/sac_5_million_steps.tar.gz` | not recorded | one JSON file, extracted to `$DATA_DIR/brax/sac_5_million_steps.json` | the last part of `rev7_gap6_seeds.py` only; the paper does not use it |

```
python data/fetch.py                # ARLBench and Risk-Aware ARLBench into ./data, checked against the manifests
python data/fetch.py --raw          # also dataset_raw/ of Risk-Aware ARLBench
python data/fetch.py --check-only   # check an existing copy (add --raw to include dataset_raw/)
```

`data/fetch.py` uses only the standard library and downloads only files that are missing. The same files with the
Hugging Face command line (`pip install huggingface_hub`, which is not in `env/requirements.txt`; older versions
call the command `huggingface-cli`):

```
hf download autorl-org/arlbench --repo-type dataset --revision b23ab1c4ccbd9a7366561a3de4c61ceca6f8a13c --include "landscapes/*.csv" --local-dir data/arlbench
hf download autorl-org/Risk-aware_ARLbench --repo-type dataset --revision 1fc86f3d8c71f0b71a70989805ccba9391cf7542 --include "dataset/*.csv" --include "dataset_raw/*.csv" --include "README.md" --local-dir data/risk_arlbench
hf download gresashala/HPO-RL-Bench-data --repo-type dataset --revision 82be25c97b2fe7f4af4557cb13f7cceee4b96413 --local-dir data/hpo_rl_bench     # about 80 GB, optional
```

Every script reads the data from `$DATA_DIR` if it is set and from `./data` otherwise. The layout below it is
`arlbench/landscapes/`, `risk_arlbench/dataset/`, `risk_arlbench/dataset_raw/`,
`hpo_rl_bench/data_hpo_rl_bench/`, `taskset/`, `brax/`.
`hporl_v4.py` reads only sub-directories of HPO-RL-Bench that contain an empty file named `.complete`. After a
complete download, create one in each `<ALG>/<Env>_<n>/` directory:
`find data/hpo_rl_bench/data_hpo_rl_bench -mindepth 2 -maxdepth 2 -type d -exec touch {}/.complete \;`

**Caches that are not shipped.** Three kinds of `.npz` file hold arrays of the raw data and are regenerated locally:

- `pilots/out/rev7_rl3_cache_main.npz` and `rev7_rl3_cache_missing_failed.npz` (HPO-RL-Bench final returns):
  `python -I pilots/rev7_rl3_cache.py`, 18 minutes, needs the 80 GB download. Read by `rev7_inflation.py rl3`,
  `rev7_gap6_seeds.py`, `v12_own_checks.py` (parts `misc` and `seeds`) and `third_implementation/a6_ab.py`.
- `second_implementation/rl1.npz`, `rl2.npz`: `python -I second_implementation/a5_load.py`.
- `third_implementation/a6_cache.npz`, `a6_raw.npz`: `python -I third_implementation/a6_load.py`, then `a6_raw.py`.

## Commands

Run from any directory. Outputs go to `pilots/out/` (or next to the script in the other two implementations) and
overwrite the saved files, so `git diff` shows any change. Run one script at a time. Each script fixes its random
seeds. Times are those of the saved runs on the hardware below or, where a saved log records none, of a later
re-run (`docs/rerun_log.md`); "data" names what must be on disk.

| Paper item | Command | Time | Data |
|---|---|---|---|
| Everything, quickly | `python verify/verify_paper.py` | 40 s (8 s without data) | ARLBench and Risk-Aware ARLBench for part B |
| Tables 2 and 3, in one command | `python reproduce_main_table.py` (runs the rows for these two tables below, then the kit) | 25 min; 4 min with `--quick` | fetched by the script |
| Table 1 | `python -I pilots/table1_counts.py` (prints the counts; `rl2_files.py` on its own lists 21 Risk-Aware ARLBench files, of which each loader drops the two in which every configuration scores zero) | 5 s | ARLBench, Risk-Aware ARLBench |
| Table 2, ARLBench, measured column with its ranges, and the lines and bands of Figures 1 and S2: no random number (ties averaged exactly, the exact distribution of the resampled median) | `python -I -B pilots/rev14_arlbench_exact.py` | 20 s | ARLBench (reads `rev13_precise.json`, `rev13_ranges.json`, `rev7_inflation_rl12.json`) |
| Table 2, ARLBench, formula columns; Figure S1; Sections 3.1 and 3.2; the shorter run for Risk-Aware ARLBench that Table B1 and the ranges of the ratios use; the same ARLBench measurement with random tie keys | `python -I pilots/rev7_inflation.py rl12 RL-1,RL-2 2` | 6 min | ARLBench, Risk-Aware ARLBench |
| Table 3, ARLBench columns; the two rates for single searches (Section 3.1, Appendix B) | `python -I pilots/rev6_units.py 2` | 3 min | ARLBench, Risk-Aware ARLBench |
| Tables 2 and 3, Risk-Aware ARLBench columns, and the numbers of Section 3 and Appendix A that follow from them (300,000 selection subsets per landscape, 20,000 halvings, 4,000,000 further subsets for two medians) | `python -I pilots/rev13_precise.py`, then `rev11_landscapes.py` | 16 min; 2 s | Risk-Aware ARLBench |
| Ranges of Table 5 and of the Risk-Aware ARLBench columns of Table 2 (the exact bootstrap distribution; 200,000 resamples beside it) | `python -I pilots/rev13_ranges.py` | 10 s | none (reads `rev13_precise.json`, `rev6_reporting.json`, `rev7_inflation_rl12.json`) |
| Tables A3 and A4; the landscapes at their minimum (Sections 2 and 3.1); floor shares of Appendix A | `python -I pilots/rev11_landscapes.py` | 2 s | ARLBench, Risk-Aware ARLBench (reads `rev7_inflation_rl12.json`, `rev6_units.json`) |
| "Ranges of these ratios run from about 0.6 to 1.6" (Section 3.2) | `python -I pilots/rev10_ratio_intervals.py` | 2 s | none (reads `rev7_inflation_rl12.json`) |
| Table B1 (variance ratio) | `python -I pilots/rev7_gap7.py` | 1 min | none (reads `rev7_inflation_rl12.{json,npz}`) |
| Section 3.2 (formula from one search) | `python -I pilots/rev6_predict.py 2` | 5 min | ARLBench, Risk-Aware ARLBench |
| Table B2 (resampling predictions) | `python -I second_implementation/a5_load.py`, `a5_half.py RL-1`, `a5_half.py RL-2`, then `a5_half_sum.py` | 1 to 4 min each; 1 s | ARLBench, Risk-Aware ARLBench |
| Tables 4, 5 and B3; Figures 2, S3, S4, S5 | `python -I pilots/rev6_reporting.py 2` | 5 min (8 min with one worker) | Risk-Aware ARLBench |
| Table E1 (coverage in the zero-error-bar landscapes and in the others) | `python -I -B pilots/rev15_coverage_split.py` | 1 s | none (reads `rev6_reporting.json`, `rev13_precise.json`, `rev9_baselines.json`, `v10_own_recompute_A_s1.json`, `v10_own_recompute_B_s1.json`) |
| Table 4, paired column; Table A2, first and last columns | `python -I pilots/rev7_hier.py` | 4 min | none |
| Table E2 (mixed model); Table A2; degrees of freedom in Table F1 | `python -I pilots/rev9_hier7.py` | 1 s | none |
| The Holm family of 36 tests (Sections 2, 4 and 8; Appendix A); Table A2, fourth row and Holm column; the model's mean coverage shortfall | `python -I pilots/rev12_holm.py` | 1 s | none (reads `rev9_hier7.json`, `rev7_hier.json`) |
| Monte Carlo error of "16 of 19" (Section 4.1); medians of Table F4 and of its order-statistics part (Appendix F); pooled row of Table F1 | `python -I pilots/rev11_digest.py` | 1 s | none (reads saved outputs; the file also holds counts and two tests that the paper does not print) |
| Normal baselines of Sections 3.1, 4 and 6; HPO-RL-Bench subset | `python -I pilots/rev9_baselines.py` | 4 s | none |
| Table G1 (seven corrections) | `python -I pilots/rev7_gap8_estimators.py`, then `rev7_gap8_digest.py` | 12 min; 1 s | Risk-Aware ARLBench |
| Table 6 (unequal searches) and Section 5. The upper block, with the abstract's 66% and 60%, comes from `rev8_pairs.py RL-2` followed by `rev8_tables.py`; its ARLBench cells from `rev8_pairs.py RL-1b` followed by `rev12_digest.py` | `python -I pilots/rev8_pairs.py RL-2` (also `RL-1`, `RL-1b`), `rev8_null.py RL-2` (also `RL-1`), `rev8_default.py RL-2` (also `RL-1`), then `rev8_tables.py`, `rev12_digest.py` and `rev8_digest.py` | 20 s to 3 min each; 2 min; 1 s; 2 s | ARLBench, Risk-Aware ARLBench |
| Table F1 (equal searches); Table F2; Figure 3 | `python -I pilots/rev8_pairs.py RL-2` (also `RL-1`, `RL-1b`), `rev8b_ties.py RL-2` (also `RL-1`), `rev9_ties_rl1b.py`, then `rev9_rankings.py` and `rev12_digest.py` | 20 to 50 s each; 14 s; 1 s | ARLBench, Risk-Aware ARLBench |
| Check of the Section 5 kernel (a second kernel; its output is in `pilots/out/not_cited/`) | `python -I pilots/rev8_check.py` | 2 min | Risk-Aware ARLBench |
| Table F3 (defaults) | `python -I third_implementation/a6_load.py`, `a6_raw.py`, `a6_cmp.py` (see `a6_cmp.py` for its arguments), then `a6_nd_sum.py` | 5 to 6 min per run; 2 s | ARLBench, Risk-Aware ARLBench |
| Section 5 and Appendix F: defaults ranked on other seeds than the one that scores them | `python -I pilots/rev18_default_ranking.py RL-1 1` (also `RL-2`, and seed 2; prints and saves nothing) | 12 s per run | ARLBench, Risk-Aware ARLBench |
| Appendix F: Monte Carlo error of Table F3 | `python -I pilots/rev13_f2_mc.py` | 2 s | none |
| Table F4; Figures 4 and S7; Section 6 | `python -I pilots/rev7_seedcost.py 1` | 2 min | ARLBench, Risk-Aware ARLBench |
| Table D1; narrowed spaces | `python -I pilots/rev7_narrow.py 2` | 2 min | ARLBench, Risk-Aware ARLBench |
| Table C1, rows 1 to 6 | `python -I pilots/rev7_rl3_cache.py`, then `rev7_inflation.py rl3 RL-3:main,RL-3:floor_min,RL-3:missing_failed 2` | 18 min; 2 min | HPO-RL-Bench |
| Table C1, last row | `python -I pilots/hporl_v4.py > pilots/out/hporl_v4.log`, then `paper3_rl3_summary.py` | 22 min; 1 s | HPO-RL-Bench |
| Table A5, Risk-Aware ARLBench rows and the ranges in the text; Appendices A and C, the numbers with repeated configurations merged | `python -I pilots/rev17_dataset_checks.py ranges`; `rev17_dataset_checks.py copies` (both print and save nothing) | 6 s; 4 min | ARLBench, Risk-Aware ARLBench; HPO-RL-Bench |
| Section 8 and Appendix A: the three landscapes with omitted configurations, restored | `python -I pilots/rev13_restored.py` | 6 min | Risk-Aware ARLBench with `dataset_raw/` (`python data/fetch.py --raw`) |
| Appendix A, seed indices | `python -I pilots/rev6_seeds_crossed.py 2`; `rev7_gap6_seeds.py` | 3 min; 17 s | ARLBench, Risk-Aware ARLBench; the HPO-RL-Bench cache and the Brax file for the last parts |
| Appendix A, "203 of the 256"; Section 2 and Appendix A, "9 of the 11" and "9 of the 19" | `python -I seed_semantics/first_checkpoint_ties.py $DATA_DIR`; `seed_semantics/seed_ties_perm.py $DATA_DIR` (also `seed_ties.py`, `seed_identity.py`) | 1 s; 19 s (26 s; 1 s) | ARLBench, Risk-Aware ARLBench with `dataset_raw/` |
| Appendix A, dependence; floor and tie rules | `python -I pilots/rev5_dependence.py > pilots/out/rev5_dependence.log`; `rev5_specification.py > pilots/out/rev5_specification.log` | 2 min; 1 min | ARLBench, Risk-Aware ARLBench |
| Appendix A, Table A7: Monte Carlo error between three repeats of every simulation | copy the repository twice; in copy K run each Monte Carlo script as `python -I -B pilots/rev13_seedrun.py K <script> <arguments>` (K = 1, 2); then `python -I -B pilots/rev13_replicates.py . <copy 1> <copy 2>` | as the scripts; 10 s | as the scripts |
| Abstract, the five claims and the worked example of Section 1, recomputed apart from the scripts above | `python -I pilots/v10_own_recompute.py A 1` (parts A, B, C, D; seeds 1, 2, 3), then `v10_own_summary.py` | 4 min, 1 min, 1 min, 1 min per seed | ARLBench, Risk-Aware ARLBench |
| Tables B1, B2 and G1, the formula column of Table D1 and the numbers that Sections 3.2, 4.1 and 6 and Appendices A to G quote from them, recomputed with a separate loader and search replay (the kit's `OWN.*` checks) | `python -I -B pilots/v12_own_checks.py PART 1` for PART in `onesearch` (also seeds 2 and 3, saved as `..._s2.json`, `..._s3.json`), `narrow`, `vratio`, `estimators`, `count`, `misc`, `resamp`, `seeds` | 25 s, 7 min, 35 s, 1 min, 1 min, 3 s, 4 min, 3 min | ARLBench, Risk-Aware ARLBench; `misc` and `seeds` also read `rev7_rl3_cache_main.npz` (not included; see above) and `misc` reads `v10_own_recompute_C_s1.json` |
| Second implementation | `python -I second_implementation/a5_load.py`, then `a5_ab.py RL-1 all`, `a5_ab.py RL-1 fin`, `a5_ab.py RL-2 all`, `a5_ab_sum.py all`, `a5_ab_sum.py fin`, `a5_rl2_precise.py`, `a5_f.py RL-1`, `a5_f.py RL-2`, `a5_gh.py 0` to `3`, `a5_gh_sum.py`, `a5_extra.py` | 1 to 4 min each | ARLBench, Risk-Aware ARLBench |
| Third implementation, other parts | `a6_ab.py`, `a6_cd.py`, `a6_e.py`, then `a6_a_sum.py`, `a6_b_sum.py`, `a6_cd_sum.py`, `a6_pairs_sum.py` | 1 to 6 min each; seconds | ARLBench, Risk-Aware ARLBench; the HPO-RL-Bench cache for `a6_ab.py` |
| All eleven figures | `python -I -B paper1/figures/paper/make_figures.py`. It runs the drawing functions of `paper1/figures/v4/make_figures_v4.py`, `paper1/figures/paper/figure3_rankings.py` and `pilots/rev8_figures.py` with the labels of the paper, and takes the lines and bands of Figures 1 and S2 from `rev14_arlbench_exact.json` | 5 s | none |
| The paper's PDF | `cd paper1/arxiv && tectonic main.tex` | 3 s | none |

The trailing `1` or `2` is the number of worker processes; results do not depend on it. `a5_ab_sum.py fin` prints
its ARLBench part and then stops with a missing-file error, as it did originally: the final-return floor applies to
ARLBench only and no Risk-Aware ARLBench file exists for it. `rev7_gap6_seeds.py` prints its ARLBench and
Risk-Aware ARLBench parts and then needs the HPO-RL-Bench cache and, for a part the paper does not use, the Brax
file.

**Figure files.** The files keep the names of the earlier figure scripts:

| Figure | File in `paper1/figures/paper/` and `paper1/arxiv/figures/` |
|---|---|
| 1 | `fig1_inflation_by_search_size` |
| 2 | `fig3_report_error` |
| 3 | `fig4_rankings` |
| 4 | `fig5_seed_cost_by_budget` |
| S1 | `fig2_measured_vs_predicted` |
| S2 | `figS1_inflation_by_seeds` |
| S3 | `figS2_report_error_k4_k16` |
| S4 | `figS3_coverage_vs_seeds` |
| S5 | `figS4_coverage_with_without_selection` |
| S6 | `figS5_default` |
| S7 | `figS7_seed_cost_return` |

**Scripts behind no number of the paper:** `rev5_units.py`, `rev5_regret.py`, `rev5_truth_noise.py`, `rev5_budgets.py`
and `rl4_brax.py`. The outputs of the first four are in `pilots/out/not_cited/`, and the README there says which script
reads which file.
Before re-running one of them, or `rev5_reliability.py`, or `make_figures_v4.py` on its own (it must then be
started in the repository root), copy the earlier outputs back to where these scripts look for them:
`cp pilots/out/not_cited/*.json pilots/out/not_cited/*.csv pilots/out/`. No command of the table above needs this:
`rev6_units.py`, `rev5_dependence.py` and `rev8_digest.py` read one earlier output each and find it in
`pilots/out/not_cited/` themselves.

**Scripts that other scripts import or read**, and that no table needs directly: `_paths.py`, `rev6_common.py`,
`rev7_common.py`, `rev8_common.py`, `v12_own.py`, `rl2_files.py`, `arl_shrink_v2.py`, `arl_comparators.py`,
`rev5_fresh_seeds.py` (imported by `rev7_gap8_estimators.py`), `rev5_reliability.py`, `arl_v2.py`, `arl_rep50.py`,
`reliability_curve.py`, `topq_crossfit.py`, `taskset_full.py`, `hporl_v2.py`, `hporl_v3.py`, and three producers of
earlier outputs that kept scripts print beside their own (`small_search.py`, `arl_alloc_v2.py`,
`metric_robustness.py`).

## Limits

- Table A5 of the paper (search spaces) is transcribed from the benchmark papers, except for the Risk-Aware ARLBench rows,
  which are read from its files. The kit checks only the numbers of configurations.
- `hporl_v4.py`, `rev7_rl3_cache.py` and `rev5_units.py` need the 80 GB HPO-RL-Bench download, and `rev5_units.py`
  also needs TaskSet. The HPO-RL-Bench block of the saved `not_cited/rev5_units.json` cannot be regenerated: it was
  computed from an earlier state of `not_cited/hporl_v3.json`, which a later run overwrote. The paper does not
  quote that block.
- HPO-RL-Bench has no manifest here, and TaskSet and the Brax file have no recorded download revision. The paper
  uses neither TaskSet nor the Brax file.
- All three implementations, the separate recomputations and the verification kit come from this project and not
  from an outside group. Their agreement is evidence against coding errors and is not an independent replication
  (paper, Section 8 and Appendix H).
- Results on HPO-RL-Bench come from one loader; its two other variants were not written a second time.
