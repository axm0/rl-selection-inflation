"""Published corrections as comparators for reporting the winner's score (RL-2, 50 seeds).

Same protocol as arl_shrink_v2.py: per repetition, 10 seeds are available for selection, 15 are "fresh", 25 are the
held-out truth. Best of k configurations on n seeds; X is the k x n matrix of selection scores.

  naive       winner's mean over its n selection seeds
  shrink      empirical-Bayes shrinkage toward the grand mean (arl_shrink_v2.shrink)
  loso, tt    leave-one-seed-out; Tibshirani & Tibshirani (2009) with seeds as folds
  bbc         bootstrap bias corrected CV (Tsamardinos et al. 2018) with seeds as the resampled units: draw n seeds with
              replacement, select on the in-bag mean, score the selected configuration on the out-of-bag seeds; mean
              over replicates that have out-of-bag seeds. Interval: 2.5 / 97.5 percentiles of the replicate scores.
  boot_max    "bootstrapped two-stage tuning" as we read Patterson et al. (2024, Sec. 3.2): for every configuration
              separately draw n of its n runs with replacement, take the maximum resampled mean; mean over replicates.
              Its stated target is idealised tuned performance, so it is scored against two targets: the true mean of
              the configuration the search selects, and the best true mean among the k searched configurations.
  fresh3, pooled, shrink_fresh   as in arl_shrink_v2.py (three extra runs)
Intervals (nominal 95%): t-interval on the n + 3 pooled seeds; t-interval on the 3 fresh seeds; bbc percentile.
Errors in units of (95th percentile - median) of true configuration quality.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, os, sys
sys.path.insert(0, "pilots")
import numpy as np
from scipy import stats
import arl_shrink_v2 as a2

rng = np.random.default_rng(71); R = 1000; NB = 200
KS, NS = (4, 8, 16, 64), (2, 3, 5)


def bbc(X):
    k, n = X.shape; draws = rng.integers(0, n, (NB, n)); W = np.zeros((NB, n)); np.add.at(W, (np.arange(NB)[:, None], draws), 1)
    J = np.argmax(W @ X.T + 1e-12 * rng.standard_normal((NB, k)), 1); oob = W == 0; cnt = oob.sum(1); ok = cnt > 0
    L = (X[J] * oob).sum(1)[ok] / cnt[ok]
    return (L.mean(), np.percentile(L, 2.5), np.percentile(L, 97.5)) if ok.any() else (np.nan, np.nan, np.nan)


def boot_max(X):
    k, n = X.shape; W = rng.multinomial(n, np.full(n, 1 / n), (NB, k))
    return float(((W * X).sum(-1) / n).max(1).mean())


def run(Y):
    C, S = Y.shape; acc, cov = {}, {}
    for _ in range(R):
        perm = rng.permutation(S); A, F, Bt = perm[:10], perm[10:25], perm[25:]
        truth = Y[:, Bt].mean(1); scale = np.percentile(truth, 95) - np.median(truth) + 1e-12
        for k in KS:
            idx = rng.choice(C, k, replace=False)
            for n in NS:
                X = Y[idx][:, A[:n]]; pick, e, hw, hwn = a2.estimators(X); tr = truth[idx[pick]]; best = truth[idx].max()
                e = {m: e[m] for m in ("naive", "shrink", "loso", "tt")}
                e["bbc"], lo, hi = bbc(X); e["boot_max"] = boot_max(X)
                fr = Y[idx[pick], F[:3]]; e["fresh3"] = fr.mean(); pooled = np.concatenate([X[pick], fr]); e["pooled"] = pooled.mean()
                e["shrink_fresh"] = (n * e["shrink"] + 3 * e["fresh3"]) / (n + 3)
                for name, v in e.items():
                    acc.setdefault((k, n, name), []).append((v - tr) / scale)
                for name in ("naive", "boot_max"):  # against idealised performance: the best true mean among the k searched
                    acc.setdefault((k, n, name + "@best"), []).append((e[name] - best) / scale)
                hp = stats.t.ppf(0.975, n + 2) * pooled.std(ddof=1) / np.sqrt(n + 3); hf = stats.t.ppf(0.975, 2) * fr.std(ddof=1) / np.sqrt(3)
                cov.setdefault((k, n, "pooled_t"), []).append(abs(e["pooled"] - tr) <= hp); cov.setdefault((k, n, "fresh3_t"), []).append(abs(e["fresh3"] - tr) <= hf)
                if np.isfinite(lo): cov.setdefault((k, n, "bbc_pct"), []).append(lo <= tr <= hi)
                acc.setdefault((k, n, "hw_pooled"), []).append(hp / scale); acc.setdefault((k, n, "hw_fresh3"), []).append(hf / scale)
    o = {f"{k}|{n}|{e}": [float(np.nanmean(v)), float(np.sqrt(np.nanmean(np.square(v))))] for (k, n, e), v in acc.items()}
    o.update({f"cov|{k}|{n}|{e}": float(np.mean(v)) for (k, n, e), v in cov.items()})
    return o


if __name__ == "__main__":
    out = {}
    for f in __import__("rl2_files").rl2_files():
        Y = a2.load_rl2(f)
        if np.ptp(Y.mean(1)) < 1e-9: continue
        out[os.path.basename(f)[:-4]] = run(Y); json.dump(out, open("pilots/out/arl_comparators.json", "w"), indent=1)
    L = list(out); med = lambda key, j: np.median([out[l][key][j] for l in L])
    print(f"RL-2: {len(L)} landscapes, R={R}, {NB} bootstrap replicates; median over landscapes of bias / RMSE; (w) = landscapes with RMSE below naive")
    for k in KS:
        for n in NS:
            row = []
            for e in ("naive", "tt", "loso", "bbc", "shrink", "boot_max", "fresh3", "pooled", "shrink_fresh"):
                w = sum(out[l][f"{k}|{n}|{e}"][1] < out[l][f"{k}|{n}|naive"][1] for l in L)
                row.append(f"{e} {med(f'{k}|{n}|{e}', 0):+.2f}/{med(f'{k}|{n}|{e}', 1):.2f}" + ("" if e == "naive" else f" ({w})"))
            print(f"  best of {k:2d}, {n} seeds: " + " | ".join(row))
            print(f"        vs best true mean among the k: naive {med(f'{k}|{n}|naive@best', 0):+.2f}/{med(f'{k}|{n}|naive@best', 1):.2f}  boot_max {med(f'{k}|{n}|boot_max@best', 0):+.2f}/{med(f'{k}|{n}|boot_max@best', 1):.2f}"
                  f" | coverage: pooled-t {np.median([out[l][f'cov|{k}|{n}|pooled_t'] for l in L]):.2f} (half-width {med(f'{k}|{n}|hw_pooled', 0):.2f}), fresh3-t {np.median([out[l][f'cov|{k}|{n}|fresh3_t'] for l in L]):.2f} (half-width {med(f'{k}|{n}|hw_fresh3', 0):.2f})"
                  + (f", bbc percentile {np.median([out[l][f'cov|{k}|{n}|bbc_pct'] for l in L]):.2f}" if f"cov|{k}|{n}|bbc_pct" in out[L[0]] else ""))
