# Saved outputs

Table and section numbers in this file are those of the paper. The files and their keys keep the labels `RL-1`,
`RL-2` and `RL-3` for ARLBench, Risk-Aware ARLBench and HPO-RL-Bench, and the logs keep the table numbers and
working labels of the time they were written (see "Names used in the files" in `docs/reproducing.md`).

Each analysis script writes `<script>.json` and `<script>.log` here (some take a seed split or dataset name and
write `<script>_<name>.*`). The files are the ones the paper's numbers were read from. Unless a row gives another
date, they were saved on 2026-12-24 and keep their original modification times; `docs/rerun_log.md` in the repository
root says which were regenerated and compared. Running a script overwrites its files.

| Files | Behind |
|---|---|
| `rev14_arlbench_exact.*` | Table 2, ARLBench, measured column with its ranges; the lines and bands of Figures 1 and S2 for both datasets. No random number: ties averaged exactly, ranges from the exact distribution of the resampled median. Produced on 2026-12-26 |
| `rev7_inflation_rl12.{json,log,npz}` | Table 2, ARLBench, formula columns, and the same measurement with random tie keys; Sections 3.1 and 3.2; Figure S1; the shorter Risk-Aware ARLBench run that Table B1 and `rev10_ratio_intervals` read. The `.npz` holds the per-halving formula values, measured values and variance ratios that `rev7_gap7.py` and the kit read |
| `rev13_precise.*` | Tables 2 and 3, Risk-Aware ARLBench columns (300,000 selection subsets per landscape, formula from 20,000 halvings, two medians topped up with 4,000,000 subsets); the abstract's first range. Produced on 2026-12-25 |
| `rev6_units.*` | Table 3, ARLBench columns; the two rates for single searches (Section 3.1, Appendix B) |
| `rev13_ranges.*` | The environment-resampling ranges of Table 5 and of the Risk-Aware ARLBench columns of Table 2: the exact bootstrap distribution, with 200,000 resamples from three seeds beside it (the ARLBench ranges of Table 2 are in `rev14_arlbench_exact.*`). Produced on 2026-12-26 |
| `rev10_ratio_intervals.*` | The ranges of the ratios, "about 0.6 to 1.6", of Section 3.2. Produced on 2026-12-25 from `rev7_inflation_rl12.json` |
| `rev11_landscapes.*` | Tables A3 and A4; the landscapes at their minimum in Sections 2, 3.1 and 8; the floor shares of Appendix A at the final checkpoint. Regenerated on 2026-12-25 with the Risk-Aware ARLBench inflation and zero-error-bar shares taken from `rev13_precise.json` |
| `rev7_gap7.*` | Table B1 |
| `rev6_predict.*` | Section 3.2, the formula fed with one search's runs |
| `rev6_reporting.*` | Tables 4, 5 and B3; counts of Section 4; dependence within Risk-Aware ARLBench; Figures 2, S3, S4, S5 |
| `rev15_coverage_split.*` | Table E1: the coverage of the interval on fresh seeds in the zero-error-bar landscapes and in the others; the sentences of Section 4.2 and Appendix E that quote it. Produced on 2026-12-26 from `rev6_reporting.json` and `rev13_precise.json`; no landscape is loaded |
| `rev7_hier.*`, `rev9_hier7.*` | Mixed model: Table 4's paired column, Table E2, Table A2 (intervals and raw p-values; the Holm adjustment that the paper prints is in `rev12_holm.*`) |
| `rev12_holm.*` | The Holm adjustment in the family of 36 tests (Sections 2, 4.1, 4.2 and 8; Appendix A; the Holm column and the fourth row of Table A2), beside the two families of 30 of `rev9_hier7.json`; the model's mean coverage shortfall of 12.2 to 16.1 points. Produced on 2026-12-25 from saved outputs. Its key `printed_in_paper_v9` holds what the paper prints |
| `rev9_baselines.*` | Normal baselines of Sections 3.1, 4.1, 4.2 and 6; the HPO-RL-Bench subset of Section 3.1 |
| `rev7_gap8_estimators.*`, `rev7_gap8_digest.*` | Table G1 (all seven estimators); corrections of Section 4.1 |
| `rev8_pairs_{rl1,rl1b,rl2}.*`, `rev8_null_{rl1,rl2}.*`, `rev8_default_{rl1,rl2}.*`, `rev8_tables.*`, `rev8_digest.*` | Table 6; Section 5; Figure S6. The upper block of Table 6 and the abstract's 66% and 60% come from `rev8_pairs_rl2.json` through `rev8_tables.json` |
| `rev8_pairs_{rl1,rl1b,rl2}.*`, `rev8b_ties_{rl1,rl2}.*`, `rev9_ties_rl1b.*`, `rev9_rankings.*` | Table F1; Table F2; Figure 3; ranking counts of Section 5 and Appendix F |
| `rev12_digest.*` | Table F1: the row of mean differences; Table 6: the upper block in ARLBench's seed split with fresh seeds; Section 5 and Appendix F: means over environments, single-environment differences, medians under unequal searches, and the share of comparisons whose two held-out means are exactly equal. Produced on 2026-12-25 from saved outputs |
| `rev11_digest.*` | Monte Carlo error of "16 of 19" in Section 4.1; the medians of Table F4 and of its order-statistics part (Appendix F); the pooled row of Table F1. It also holds counts and two coverage tests (each in a family of 30) that the paper does not print |
| `rev13_f2_mc.*` | Appendix F: a redraw estimate of the Monte Carlo error of each entry of Table F3 (the paper prints it beside the figure from three repeats), by redraws within the saved per-landscape standard errors. No landscape is loaded |
| `rev7_seedcost.*` | Table F4; Section 6; Figures 4 and S7 |
| `rev7_narrow.*` | Table D1; narrowed spaces in Sections 3.1 and 6 |
| `rev7_inflation_rl3.{json,log}`, `rev7_rl3_cache.log` | Table C1, rows 1 to 6; HPO-RL-Bench in Section 3.1. The log of the cache lists each landscape's shape and failure share; the cached arrays are not included |
| `hporl_v4.*`, `paper3_rl3_summary.*` | Table C1, last row; run counts of Appendix C |
| `rev13_restored.*` | Section 8 and Appendix A: the three Risk-Aware ARLBench landscapes whose released files omit configurations, with those configurations restored. Produced on 2026-12-25 |
| `rev6_seeds_crossed.*`, `rev7_gap6_seeds.*` | Seed indices, Appendix A |
| `rev5_dependence.*`, `rev5_specification.*` | Dependence between landscapes; floor and tie rules, Appendix A |
| `rev13_replicates.*` | Appendix A and Table A7: the value of every check of the kit's part A in three sets of result files, the saved one and two repeats of every simulation script with independent random numbers (`rev13_seedrun.py`, offsets 1 and 2), side by side. Regenerated on 2026-12-26 with the present kit |
| `v10_own_recompute_{A,B,C,D}_s{1,2,3}.json`, `v10_own_summary.json` | The abstract, the five claims and the worked example of Section 1, recomputed from the raw files by a separate script, three seeds. Produced on 2026-12-25 |
| `v12_own_checks_{onesearch,onesearch_s2,onesearch_s3,narrow,vratio,estimators,count,misc,resamp,seeds}.json` | Separate recomputations (own loader and search replay, `v12_own_checks.py`) of Tables B1, B2 and G1, the formula column of Table D1 and the numbers that Sections 3.2, 4.1 and 6 and Appendices A to G quote; the kit compares each with the printed value (`OWN.*`). Produced on 2026-12-26 |
| `not_cited/` | 27 files that no number of the paper comes from and that the kit does not read. Some scripts read them when re-run; see `not_cited/README.md` |

No output is kept for `arl_comparators.py`, `rev5_fresh_seeds.py`, `rl4_brax.py` and `hporl_v2.py`: they are here
because other scripts import functions from them.

Licences: these files are statistics derived from third-party data. Entries for RL-2 (landscape names starting
`dqn_`, `ppo_` or `sac_` followed by `cc_`, `brax_`, `minigrid_` or `xland_`; environment names of the same form
without the algorithm; the keys `RL-2` and `rl2`) are adapted from the Risk-Aware ARLBench Performance Dataset
and are offered under CC BY-SA 4.0. Entries for RL-3 (keys `RL-3:...`, names such as `PPO|Acrobot-v1`) are
statistics computed from HPO-RL-Bench, whose paper states an MIT licence and whose repository carries no licence
file. `rev7_gap6_seeds.*` also holds statistics of the Brax SAC sweep (Apache-2.0). See `LICENSE` and
`THIRD_PARTY.md`.

Machine-specific strings: none. The scripts print repository-relative paths only.
