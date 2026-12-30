# Third-party data

No third-party data file is included in this repository. The result files contain statistics computed from the
datasets below, and one pair of files prints ten raw values (ARLBench row). Licence statements are as read on the
sources' pages in December 2026 and have not been checked by a lawyer; where a source states no licence, that is
said. `LICENSES/` holds the BSD 3-Clause text of ARLBench and the addresses of the CC BY-SA 4.0 licence.

| Dataset | Source and revision | Licence stated by the source | What this repository contains | Please cite |
|---|---|---|---|---|
| RL-1: ARLBench landscapes | Hugging Face dataset `autorl-org/arlbench`, revision `b23ab1c4ccbd9a7366561a3de4c61ceca6f8a13c`, downloaded 2026-12-24 | BSD 3-Clause, "Copyright (c) 2024, AutoML Hannover" (code repository and dataset card) | Per-landscape and per-environment statistics (`pilots/out/`, `second_implementation/`, `third_implementation/`, `seed_semantics/`); ten raw returns of one landscape at its first checkpoint, one per seed, in `seed_semantics/first_checkpoint_ties.json` and `.log`; file hashes | Becktepe, Dierkes, Benjamins, Mohan, Salinas, Rajan, Hutter, Hoos, Lindauer and Eimer. ARLBench: Flexible and Efficient Benchmarking for Hyperparameter Optimization in Reinforcement Learning. Journal of Data-centric Machine Learning Research 3, 2026. arXiv:2409.18827 |
| RL-2: Risk-Aware ARLBench Performance Dataset | Hugging Face dataset `autorl-org/Risk-aware_ARLbench`, revision `1fc86f3d8c71f0b71a70989805ccba9391cf7542`, downloaded 2026-12-24 | CC BY-SA 4.0 (dataset card) | Per-landscape and per-environment statistics in the same four directories, offered under CC BY-SA 4.0 as adapted material (aggregated; of the 22 files, `pilots/rl2_files.py` drops one that is byte-identical to another and each loader drops the two in which every configuration scores zero, which leaves the 19 used); five lines of the dataset's README quoted in `pilots/out/rev7_gap6_seeds.log`; file hashes | Che, Tseng, Eimer, Lindauer and von Rohr. Efficient Heteroscedastic Bayesian Optimization for Risk-Aware AutoRL. Reinforcement Learning Journal, 2026 (RLC 2026). arXiv:2607.26680 |
| RL-3: HPO-RL-Bench | Hugging Face dataset `gresashala/HPO-RL-Bench-data`, revision `82be25c97b2fe7f4af4557cb13f7cceee4b96413`, downloaded 2026-12-24 | MIT according to the benchmark's paper (Shala et al. 2024, Appendix E: "We provide HPO-RL-Bench 1.0 under an MIT License"); no licence file on the data page or in the code repository (checked 2026-12-25) | Statistics per landscape or per environment only; no raw file and no cache of its arrays. In `pilots/out/`: `rev7_inflation_rl3.{json,log}`, `rev7_rl3_cache.log`, `hporl_v4.*`, `paper3_rl3_summary.*`, `rev7_gap6_seeds.*`, `rev5_dependence.*`, `rev5_specification.*`, `rev9_baselines.*`, `rev13_replicates.*`, `v12_own_checks_misc.json`, `v12_own_checks_seeds.json`. In `pilots/out/not_cited/`: `hporl_v3.json`, `arl_shrink_v2.*`, `rev5_budgets.*`, `rev5_reliability.*`, `rev5_units.*`. In `third_implementation/`: `a6_b.log`, `a6_b_s1.json`, `a6_b_sum.log`. The kit's saved logs in `verify/` print the values it checks | Shala, Pineda Arango, Biedenkapp, Hutter and Grabocka. HPO-RL-Bench: A Zero-Cost Benchmark for HPO in Reinforcement Learning. AutoML 2024, PMLR 256 |
| TaskSet | No download record was kept for the copy that was used (1,162 `.npz` files and `tasks.json`; hashes of the `.npz` files in `data/MANIFEST.taskset.sha256`) | Code repository Apache-2.0; its README gives CC BY 4.0 for datasets in the repository; nothing stated for the storage bucket | Summary statistics per task, all in `pilots/out/not_cited/`: `rev5_units.{json,log}`, `taskset_full.json`, `reliability_curve.csv`, `topq_crossfit.csv`, `rev5_reliability.{json,log}`; the paper does not use them | Metz, Maheswaranathan, Sun, Freeman, Poole and Sohl-Dickstein. Using a Thousand Optimization Tasks to Learn Hyperparameter Search Strategies. arXiv:2002.11887, 2020 |
| Brax SAC sweep | GitHub repository `google/brax`, file `datasets/sac_5_million_steps.tar.gz`; revision and download date of the copy that was used not recorded | Repository `LICENSE`: Apache License, Version 2.0. The `datasets/` folder has its own README, which describes the files ("results from hyperparameter sweeps for SAC and PPO as zipped json files") and states no separate licence | Statistics computed from the sweep in two files, `pilots/out/rev7_gap6_seeds.json` and `pilots/out/rev7_gap6_seeds.log`; no raw value. The paper does not use them. `pilots/rl4_brax.py` is included because `pilots/rev7_gap6_seeds.py` imports it for that part | As the repository's README asks: C. Daniel Freeman, Erik Frey, Anton Raichuk, Sertan Girgin, Igor Mordatch and Olivier Bachem. Brax - A Differentiable Physics Engine for Large Scale Rigid Body Simulation. Software, 2021. http://github.com/google/brax |

The bibliographic details above are copied from the paper's reference list, which records that the volume and
pages of the Risk-Aware ARLBench paper were not verified. The Brax row is not from the paper: its licence, file name and citation were read on
the repository's `main` branch on 2026-12-25 (`LICENSE`, `README.md`, `datasets/README.md`).

## What the MIT licence covers

The MIT licence in `LICENSE` covers the code in this repository: pilots/*.py,
second_implementation/*.py, third_implementation/*.py, seed_semantics/*.py,
data/fetch.py, reproduce_main_table.py, verify/*.py,
paper1/figures/v4/make_figures_v4.py and paper1/figures/paper/*.py.

It does NOT cover:

* the paper (paper1/arxiv/main.pdf, main.tex, refs.bib) and its figures
  (paper1/figures/, paper1/arxiv/figures/). They are included so that the
  build can be repeated; their licence is the one the author chooses when the
  paper is posted, and until then all rights in them are reserved;
* the datasets, none of which is included;
* the terms that govern the result files derived from the datasets
  (pilots/out/ and the .json, .npz and .log files in second_implementation/,
  third_implementation/ and seed_semantics/). Those files contain statistics computed from
  third-party data and are governed as follows.

* Results derived from the ARLBench landscapes (RL-1): the data are BSD
  3-Clause, Copyright (c) 2024, AutoML Hannover. Keep that notice with any
  redistribution of RL-1-derived tables; the full text of that licence is in
  LICENSES/BSD-3-Clause-ARLBench.txt. Ten raw values of one ARLBench
  landscape, one per seed, are printed in
  seed_semantics/first_checkpoint_ties.json and .log.
* Results derived from the Risk-Aware ARLBench Performance Dataset (RL-2): the
  data are CC BY-SA 4.0. Per-landscape and per-environment tables derived from
  them are adapted material and are offered under CC BY-SA 4.0, with
  attribution to the dataset authors (Che et al., RLC 2026) and a statement
  that they were modified (aggregated into statistics). pilots/out/README.md
  says how to recognise them. The licence: LICENSES/CC-BY-SA-4.0.txt,
  https://creativecommons.org/licenses/by-sa/4.0/
* Results derived from HPO-RL-Bench (RL-3): the benchmark's paper states an
  MIT License (Shala et al. 2024, Appendix E); the data repository and the
  code repository carry no licence file. Only statistics computed from it
  are included; no raw file and no cache of its arrays is redistributed.
* Results derived from TaskSet: the code repository is Apache-2.0 and its README
  gives CC BY 4.0 for datasets in the repository; nothing is stated for the
  storage bucket. Only summary statistics are included.
* Results derived from the Brax SAC sweep (two files, see THIRD_PARTY.md):
  the google/brax repository is under the Apache License, Version 2.0
  (https://www.apache.org/licenses/LICENSE-2.0). Only statistics computed
  from the sweep are included.

This is a description of the author's understanding and not legal advice.
