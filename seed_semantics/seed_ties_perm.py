# Permutation test: count of exact ties between different configurations in the same
# seed column, against the null where each configuration's values are shuffled across
# seed positions independently (destroys any shared seed index, keeps each config's values).
import sys, glob, os
import numpy as np, pandas as pd
rng = np.random.default_rng(0)

def same_col_ties(X):
    tot = 0
    for s in range(X.shape[1]):
        a = X[:, s]; a = a[np.isfinite(a)]
        _, c = np.unique(a, return_counts=True)
        tot += int((c * (c - 1) // 2).sum())
    return tot

def strip(X):
    X = np.asarray(X, float).copy()
    v = X[np.isfinite(X)]
    if v.size == 0: return X
    vals, cnt = np.unique(v, return_counts=True)
    X[X == vals[cnt.argmax()]] = np.nan          # modal value (ceiling/floor/zero)
    if np.isfinite(X).any():
        mx, mn = np.nanmax(X), np.nanmin(X)
        X[(X == mx) | (X == mn)] = np.nan
    return X

def test(X, B=500):
    X = strip(X)
    obs = same_col_ties(X)
    null = np.empty(B)
    for b in range(B):
        P = np.array([rng.permutation(r) for r in X])
        null[b] = same_col_ties(P)
    p = (1 + (null >= obs).sum()) / (B + 1)
    return obs, null.mean(), null.max(), p

base = sys.argv[1]
print("RL-1: landscape | checkpoint | observed same-seed ties | null mean | null max | p")
for f in sorted(glob.glob(os.path.join(base, 'arlbench/landscapes/*.csv'))):
    d = pd.read_csv(f); steps = sorted(d.training_steps.unique()); name = os.path.basename(f)[:-4]
    for lab, st in (('first', steps[0]), ('final', steps[-1])):
        X = d[d.training_steps == st].pivot(index='config_id', columns='seed', values='performance').values
        o, m, mx, p = test(X)
        print(f"{name:36s} {lab:5s} {o:8d} {m:10.1f} {mx:8.0f} {p:.4f}")
print("RL-2: landscape | observed same-position ties | null mean | null max | p")
for f in sorted(glob.glob(os.path.join(base, 'risk_arlbench/dataset/*.csv'))):
    d = pd.read_csv(f); name = os.path.basename(f)[:-4]
    X = np.array([np.array(s.strip('[]').replace('\n', ' ').split(','), float) for s in d.performance])
    o, m, mx, p = test(X, B=200)
    print(f"{name:36s} {o:8d} {m:10.1f} {mx:8.0f} {p:.4f}")
print("RL-2 raw vs processed")
for f in sorted(glob.glob(os.path.join(base, 'risk_arlbench/dataset_raw/*.csv'))):
    r = pd.read_csv(f); name = os.path.basename(f)[:-8]
    p = pd.read_csv(os.path.join(base, 'risk_arlbench/dataset', name + '.csv'))
    Xr = [np.array(s.strip('[]').replace('\n', ' ').split(','), float) for s in r.performance]
    lens = set(len(x) for x in Xr)
    nan_any = sum(np.isnan(x).any() for x in Xr); nan_mean = int(r.mean_performance.isna().sum())
    big = int((r.mean_performance.abs() > 1e5).sum())
    Xp = [np.array(s.strip('[]').replace('\n', ' ').split(','), float) for s in p.performance]
    print(f"{name:34s} raw rows {len(r)} lens {lens} rows-with-NaN-run {nan_any} NaN-mean {nan_mean} |mean|>1e5 {big} processed rows {len(p)} processed NaN runs {sum(np.isnan(x).sum() for x in Xp)} budget {r.budget.unique()[:3]}")
