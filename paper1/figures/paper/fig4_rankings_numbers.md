# Numbers drawn in fig4_rankings, Figure 3 of the paper (the files and keys keep the labels RL-1 and RL-2 for ARLBench and Risk-Aware ARLBench)

Written by `paper1/figures/paper/figure3_rankings.py` from `pilots/out/rev8b_ties_rl2.json` (panel a) and the saved `pilots/out/rev8_pairs_*.json`, `rev8_null_*.json` (panels b, c).

Panel a (RL-2, both algorithms best of 16 on 3 seeds, R = 100,000 comparisons per environment; share of ALL comparisons, %, with Monte Carlo standard error from 20 batch means in brackets; environments ordered by the absolute true gap, smallest last as at the bottom of the panel). 'right' is the remainder and is not drawn; 'wrong, of ranked' = wrong / (1 - tied).

| Environment | Algorithms | abs. true gap, top-quarter seed SDs | search-time: wrong | search-time: tied | search-time: right | search-time: wrong, of ranked | fresh: wrong | fresh: tied | fresh: right | truths tied |
|---|---|---|---|---|---|---|---|---|---|---|
| cc_pendulum | ppo v sac | 9.56 | 0.0 (0.00) | 0.0 (0.00) | 100.0 (0.00) | 0.0 (0.00) | 0.1 (0.01) | 0.0 (0.00) | 99.9 (0.01) | 0.0 (0.00) |
| brax_halfcheetah | ppo v sac | 6.89 | 0.0 (0.01) | 0.0 (0.00) | 100.0 (0.01) | 0.0 (0.01) | 0.1 (0.01) | 0.0 (0.00) | 100.0 (0.01) | 0.0 (0.00) |
| xland_empty_random | dqn v ppo | 6.72 | 0.0 (0.00) | 0.0 (0.00) | 100.0 (0.00) | 0.0 (0.00) | 0.0 (0.01) | 0.0 (0.00) | 100.0 (0.01) | 0.0 (0.00) |
| cc_mountain_car | dqn v ppo | 1.41 | 12.1 (0.08) | 0.1 (0.01) | 87.6 (0.08) | 12.1 (0.08) | 10.8 (0.10) | 4.6 (0.08) | 84.6 (0.09) | 0.2 (0.01) |
| xland_four_rooms | dqn v ppo | 1.08 | 14.4 (0.13) | 0.0 (0.00) | 85.6 (0.13) | 14.4 (0.13) | 13.4 (0.09) | 0.0 (0.00) | 86.6 (0.09) | 0.0 (0.00) |
| cc_cartpole | dqn v ppo | 0.94 | 14.1 (0.17) | 21.5 (0.11) | 64.3 (0.18) | 18.0 (0.21) | 16.8 (0.10) | 3.1 (0.05) | 80.2 (0.10) | 0.0 (0.00) |
| cc_acrobot | dqn v ppo | 0.74 | 20.2 (0.12) | 0.0 (0.00) | 79.8 (0.12) | 20.2 (0.12) | 16.9 (0.11) | 0.0 (0.00) | 83.1 (0.11) | 0.0 (0.00) |
| cc_continuous_mountain_car | ppo v sac | 0.35 | 36.7 (0.18) | 0.0 (0.00) | 63.3 (0.19) | 36.7 (0.18) | 32.1 (0.16) | 0.0 (0.00) | 67.9 (0.16) | 0.0 (0.00) |
| brax_fast | ppo v sac | 0.19 | 23.6 (0.16) | 62.8 (0.16) | 13.6 (0.10) | 63.4 (0.27) | 24.6 (0.13) | 8.8 (0.07) | 66.5 (0.15) | 0.1 (0.01) |

Over the nine environments: search-time wrong, median 14.1, mean 13.5; search-time tied, mean 9.4; fresh wrong, median 13.4, mean 12.7; fresh tied, mean 1.8. Largest Monte Carlo standard error of a drawn share: 0.18 points.

Panel b (RL-1 in its layout with fresh seeds, rev8_pairs_rl1b.json; exact ties are split evenly between ahead and behind, as in Table 6): favoured best of 16, baseline best of 4, 3 seeds.

| Collection | scenarios | favoured truly ahead %, mean | favoured reported ahead %, mean | scenarios above the diagonal |
|---|---|---|---|---|
| RL-1 | 42 | 66.7 | 70.2 | 37 |
| RL-2 | 18 | 59.7 | 66.2 | 13 |

Panel c (unchanged from rev8_fig1_rankings): one algorithm against itself, best of 16 against best of 4 on 3 seeds.

| Collection | landscapes | larger search truly ahead %, median (range) | larger search reported ahead %, median |
|---|---|---|---|
| RL-1 | 42 | 74.8 (51.1 to 79.4) | 79.9 |
| RL-2 | 19 | 71.8 (48.8 to 79.5) | 79.7 |
