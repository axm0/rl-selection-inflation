# Seed-index checks behind two statements of Appendix A

Four read-only scripts. Each takes the dataset directory as its first argument (the directory that holds
`arlbench/` and `risk_arlbench/`). They need numpy and pandas. `seed_identity.py`, `seed_ties.py` and
`seed_ties_perm.py` are the scripts of the original analysis; `first_checkpoint_ties.py` was written afterwards,
because the count it prints had been made interactively and not saved.

| Script | Output here | What it prints | Statement in the paper |
|---|---|---|---|
| `first_checkpoint_ties.py DATA_DIR` | `first_checkpoint_ties.{log,json}` | For `cc_pendulum_sac` at its first checkpoint: per seed, how many configurations share one exact return, and whether they are the configurations that have not yet made an update | "203 of the 256 configurations, those that have not yet made an update, share one exact return per seed" |
| `seed_ties_perm.py DATA_DIR` | `seed_ties_perm.log` | Exact ties between different configurations in the same seed column (RL-1) or list position (RL-2), against 500 or 200 shuffles of each configuration's values; then the row counts of RL-2's raw and processed files | "Exact ties ... fall in the same list position in 9 of the 19 landscapes" |
| `seed_ties.py DATA_DIR out.json` | `seed_ties.log`, `seed_ties.json` | Rates of exact ties in the same and in different seed columns | supports the same statement |
| `seed_identity.py DATA_DIR` | `seed_identity.log` | For ten matched RL-1 / RL-2 landscape pairs, whether the tied return values of RL-1 seed s reappear at RL-2 list position s | RL-2 does not document whether a list position is a seed |

The four outputs were produced on 2026-12-25 (1 s, 19 s, 26 s and under 1 s). No output of the original runs had
been saved, so there was no file to compare them with. `seed_ties_perm.py` reads `risk_arlbench/dataset_raw/`
(`python data/fetch.py --raw`); without it the script prints everything except its last block.

How the kit reads them: "9 of the 19" counts the landscapes the paper uses in which the observed number of
same-position ties exceeds every one of the 200 shuffles. The paper's next sentence, "The other 10 show no excess
over shuffled positions: eight have at most 48 exact ties, and two have 271 and 425, within the range of the
shuffles", is checked from the same log: ten landscapes at or below the largest shuffle, eight of them with 0 to
48 ties, and for `sac_brax_fast` (271) and `ppo_cc_acrobot` (425) a permutation p-value that puts shuffles on
both sides of the observed count (0.55 and 0.11).
