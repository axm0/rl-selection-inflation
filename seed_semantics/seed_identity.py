# Does RL-2 list position i correspond to ARLBench seed value i?  Compare the sets of
# "tied" return values (values shared by >=2 configurations in one seed column) between
# RL-1 seed s (all checkpoints pooled) and RL-2 position i.  A diagonal pattern s == i
# would identify RL-2 positions 0..9 with seeds 0..9.
import sys, os
import numpy as np, pandas as pd
base = sys.argv[1]
pairs = [('cc_cartpole_ppo','ppo_cc_cartpole'),('cc_pendulum_ppo','ppo_cc_pendulum'),('cc_cartpole_dqn','dqn_cc_cartpole'),
         ('minigrid_door_key_ppo','ppo_xland_door_key'),('minigrid_empty_random_ppo','ppo_xland_empty_random'),
         ('minigrid_four_rooms_ppo','ppo_xland_four_rooms'),('minigrid_empty_random_dqn','dqn_xland_empty_random'),
         ('cc_acrobot_ppo','ppo_cc_acrobot'),('cc_pendulum_sac','sac_cc_pendulum'),('cc_continuous_mountain_car_sac','sac_cc_continuous_mountain_car')]
def tied(vals, extremes):
    v = np.asarray(vals, float); v = v[np.isfinite(v)]
    u, c = np.unique(np.round(v, 4), return_counts=True)
    return set(u[c >= 2]) - extremes
for a, b in pairs:
    d1 = pd.read_csv(os.path.join(base, 'arlbench/landscapes', a + '.csv'))
    d2 = pd.read_csv(os.path.join(base, 'risk_arlbench/dataset', b + '.csv'))
    X2 = np.array([np.array(s.strip('[]').replace('\n', ' ').split(','), float) for s in d2.performance])
    allv = np.concatenate([np.round(d1.performance.dropna().values, 4), np.round(X2[np.isfinite(X2)], 4)])
    u, c = np.unique(allv, return_counts=True)
    # drop the globally commonest values (ceilings, floors, zero) so they cannot drive matches
    extremes = set(u[np.argsort(c)[-3:]]) | {u.min(), u.max()}
    S1 = {s: tied(d1[d1.seed == s].performance.values, extremes) for s in range(10)}
    S2 = {i: tied(X2[:, i], extremes) for i in range(X2.shape[1])}
    M = np.array([[len(S1[s] & S2[i]) for i in range(X2.shape[1])] for s in range(10)])
    diag = np.array([M[s, s] for s in range(10)])
    off = M[:, :].sum() - diag.sum()
    print(f"{a} vs {b}: tied-value set sizes RL-1 {[len(S1[s]) for s in range(10)]} RL-2(first 10) {[len(S2[i]) for i in range(10)]}")
    print(f"   diagonal matches (s==i) {diag.tolist()}  sum {diag.sum()};  off-diagonal mean per cell {off/(M.size-10):.2f}, max off-diag {np.max(M - np.diag(np.diag(M[:, :10])) @ np.eye(10, M.shape[1])):.0f}")
    print(f"   best-matching RL-2 position for each RL-1 seed: {M.argmax(axis=1).tolist()} with counts {M.max(axis=1).tolist()}")
