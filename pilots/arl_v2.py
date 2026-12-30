"""ARLBench reanalysis, version 2: applies the fixes from an internal check.

- Returns are clipped at a robust per-landscape floor (Q1 - 3*IQR of all values); missing runs get the floor.
- All statistics are rank-based or use a robust scale (95th percentile minus median of truth).
- Strategies share one configuration permutation and one seed split per repetition (common random numbers).
- Budgets are restricted to cells where no strategy exhausts the 256-configuration pool.
- Intervals: bootstrap over environments (landscapes of the same environment are resampled together).

Sections
  A  how stable is one seed's standing: within-configuration Spearman between checkpoint t and the final one
  B  how well does one seed rank configurations: Spearman with held-out truth, raw and disattenuated
  C  optimism of tuned scores: naive report vs leave-one-seed-out report
  D  seeds per configuration at a fixed budget of full runs (random search)
  E  early stopping: successive halving vs one-seed random search
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os
import numpy as np, pandas as pd
from scipy.stats import rankdata

R, T = 200, 10
rng = np.random.default_rng(11)


def load(f):
    d = pd.read_csv(f, usecols=["config_id", "training_steps", "performance", "seed"])
    ts, cs, ss = (np.sort(d[c].unique()) for c in ("training_steps", "config_id", "seed"))
    Y = np.full((len(cs), len(ss), len(ts)), np.nan)
    Y[np.searchsorted(cs, d.config_id), np.searchsorted(ss, d.seed), np.searchsorted(ts, d.training_steps)] = d.performance
    v = Y[np.isfinite(Y)]
    q1, q3 = np.percentile(v, [25, 75])
    floor = q1 - 3 * (q3 - q1)
    n_clip = int((v < floor).sum()); n_nan = int((~np.isfinite(Y)).sum())
    Y = np.where(np.isfinite(Y), Y, floor)
    return np.maximum(Y, floor), n_clip / Y.size, n_nan / Y.size


def sp(x, y):
    if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def pct(truth, c):
    return (rankdata(truth)[c] - 1) / (len(truth) - 1)


def analyse(Y):
    C, S, _ = Y.shape
    o = {}
    # A: seed standing over time (only configurations whose seeds differ at both checkpoints)
    A = np.full((C, T), np.nan)
    for c in range(C):
        for t in range(T):
            A[c, t] = sp(Y[c, :, t], Y[c, :, -1])
    o["A_seed_rank"] = [float(np.nanmean(A[:, t])) for t in range(T)]
    o["A_n_cfg_used"] = int(np.isfinite(A[:, 4]).sum())
    B1 = {t: [] for t in range(T)}; rel = []
    curse = {}; seeds = {}; es = {}
    for _ in range(R):
        perm = rng.permutation(S); Aset, Bset = perm[: S // 2], perm[S // 2:]
        truth = Y[:, Bset, -1].mean(1)
        scale = np.percentile(truth, 95) - np.median(truth) + 1e-12
        rel.append(sp(Y[:, Aset, -1].mean(1), truth))
        for t in range(T):
            B1[t].append(sp(Y[:, Aset[0], t], truth))
        order = rng.permutation(C)                     # common random numbers: every strategy uses a prefix
        for k in (16, 64):
            idx = order[:k]
            X1 = Y[idx][:, Aset[:1], -1]
            b = idx[np.argmax(X1.mean(1))]
            curse.setdefault(f"k{k}_n1_naive", []).append((X1.max() - truth[b]) / scale)
            for n in (2, 3, 5):
                X = Y[idx][:, Aset[:n], -1]
                pick = np.argmax(X.mean(1)); tr = truth[idx[pick]]
                loso = np.mean([X[np.argmax(np.delete(X, j, 1).mean(1)), j] for j in range(n)])
                curse.setdefault(f"k{k}_n{n}_naive", []).append((X[pick].mean() - tr) / scale)
                curse.setdefault(f"k{k}_n{n}_loso", []).append((loso - tr) / scale)
        for Bud in (15, 30, 60):                        # divisible by 1, 2, 3, 5; k <= 60 < 256
            for n in (1, 2, 3, 5):
                idx = order[: Bud // n]
                seeds.setdefault(f"B{Bud}_n{n}", []).append(pct(truth, idx[np.argmax(Y[idx][:, Aset[:n], -1].mean(1))]))
        for Bud in (15, 30, 60):
            # successive halving, eta 3, rungs at checkpoints 1, 3, 10, one seed; cost per start 0.1 + 0.2/3 + 0.7/9
            k0 = int(Bud / (0.1 + 0.2 / 3 + 0.7 / 9)); idx = order[:k0]
            for r in (1, 3):
                idx = idx[np.argsort(-Y[idx, Aset[0], r - 1])[: max(1, len(idx) // 3)]]
            es.setdefault(f"B{Bud}_SH3", []).append(pct(truth, idx[np.argmax(Y[idx, Aset[0], -1])]))
            # fixed partial fidelity: one seed, all stopped at checkpoint 5 or 7, winner finished
            for f in (5, 7):
                k = int((Bud - (1 - f / T)) / (f / T)); idx = order[:k]
                es.setdefault(f"B{Bud}_stop{f}", []).append(pct(truth, idx[np.argmax(Y[idx, Aset[0], f - 1])]))
            es.setdefault(f"B{Bud}_RS1", []).append(pct(truth, order[:Bud][np.argmax(Y[order[:Bud], Aset[0], -1])]))
    o["reliability"] = float(np.nanmean(rel))
    o["B_cfg_rank_1seed"] = [float(np.nanmean(B1[t])) for t in range(T)]
    o["C"] = {k: float(np.mean(v)) for k, v in curse.items()}
    o["D"] = {k: float(np.mean(v)) for k, v in seeds.items()}
    o["E"] = {k: float(np.mean(v)) for k, v in es.items()}
    return o


if __name__ == "__main__":
    res = {}
    for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
        name = os.path.basename(f)[:-4]
        Y, clip, nan = load(f)
        res[name] = analyse(Y); res[name]["clip_frac"] = clip; res[name]["nan_frac"] = nan
        print(name, "done", flush=True)
    json.dump(res, open("pilots/out/arl_v2.json", "w"))
    names = list(res); env = np.array([n.rsplit("_", 1)[0] for n in names]); envs = sorted(set(env))
    brng = np.random.default_rng(5)

    def ci(fn, stat=np.nanmean):
        v = np.array([fn(res[n]) for n in names], float)
        boots = []
        for _ in range(2000):
            pick = brng.choice(len(envs), len(envs))
            idx = np.concatenate([np.where(env == envs[i])[0] for i in pick])
            boots.append(stat(v[idx]))
        return stat(v), np.nanpercentile(boots, 2.5), np.nanpercentile(boots, 97.5)

    f3 = lambda t: "%.2f [%.2f, %.2f]" % t
    print(f"\n{len(names)} landscapes, {len(envs)} environments; clipped values: median {np.median([res[n]['clip_frac'] for n in names]):.4f}, max {max(res[n]['clip_frac'] for n in names):.3f}")
    print("\nA. Seed standing vs final (median over landscapes [95% CI, clustered by environment])")
    for t in (0, 2, 4, 6, 8):
        print(f"   at {10*(t+1)}% of training: " + f3(ci(lambda r, t=t: r["A_seed_rank"][t], np.nanmedian)))
    print("B. One-seed configuration ranking vs held-out truth (median [CI]); truth reliability " + f3(ci(lambda r: r["reliability"], np.nanmedian)))
    for t in (0, 2, 4, 9):
        print(f"   at {10*(t+1)}%: raw " + f3(ci(lambda r, t=t: r["B_cfg_rank_1seed"][t], np.nanmedian)) + "  disattenuated " + f3(ci(lambda r, t=t: r["B_cfg_rank_1seed"][t] / np.sqrt(max(r["reliability"], 1e-6)), np.nanmedian)))
    print("C. Optimism of the tuned score, in units of (95th percentile - median) of true configuration quality (median [CI])")
    for k in (16, 64):
        print(f"   best of {k}: 1 seed naive " + f3(ci(lambda r: r["C"][f"k{k}_n1_naive"], np.nanmedian)))
        for n in (2, 3, 5):
            print(f"      {n} seeds: naive " + f3(ci(lambda r: r["C"][f"k{k}_n{n}_naive"], np.nanmedian)) + "   leave-one-seed-out " + f3(ci(lambda r: r["C"][f"k{k}_n{n}_loso"], np.nanmedian)))
    print("D. Seeds per configuration at a fixed budget: mean percentile rank of the chosen configuration, and difference from one seed [CI]")
    for Bud in (15, 30, 60):
        print(f"   budget {Bud}: 1 seed " + f3(ci(lambda r: r["D"][f"B{Bud}_n1"])) + " | " + " | ".join(f"{n} seeds minus 1 seed " + "%+.3f [%+.3f, %+.3f]" % ci(lambda r, n=n: r["D"][f"B{Bud}_n{n}"] - r["D"][f"B{Bud}_n1"]) for n in (2, 3, 5)))
    print("E. Early stopping vs one-seed random search at equal budget: difference in mean percentile rank [CI]")
    for Bud in (15, 30, 60):
        print(f"   budget {Bud}: RS1 " + f3(ci(lambda r: r["E"][f"B{Bud}_RS1"])) + " | " + " | ".join(f"{k} " + "%+.3f [%+.3f, %+.3f]" % ci(lambda r, k=k: r["E"][f"B{Bud}_{k}"] - r["E"][f"B{Bud}_RS1"]) for k in ("SH3", "stop5", "stop7")))
