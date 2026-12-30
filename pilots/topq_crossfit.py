"""Top-quarter rows of Section 3.1 with the pool chosen on seeds that are not used for anything else.

reliability_curve.py chooses the "top quarter" of configurations by their mean over ALL seeds and then measures
reliability on those same seeds. That squeezes the selected means together and biases reliability down.
Here the pool is chosen on a separate subset P of seeds and everything is measured on the rest, which
errs the other way when P is small (the chosen set is wider than the true top quarter). With RL-2's 50 seeds
(P = 20) the two agree and that row is the anchor; for the others the two numbers bracket the truth.

Per landscape: reliability (ICC of one run), one-run ranking vs held-out truth (Spearman), inflation of best-of-16
on one run in units of (95th percentile - median) of the truth of ALL configurations... no: of the pool, as before.
Seeds: RL-1 10 (P 4, select 3, truth 3); RL-2 50 (P 20, select 15, truth 15); SL 5 (P 2, select 1, truth 2).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import glob, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "pilots")
import arl_v2
from rl2_files import rl2_files
from scipy.stats import rankdata
num = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan|-?inf"); rng = np.random.default_rng(77)


def clip(Y):
    v = Y[np.isfinite(Y)]
    if v.size == 0: return None
    q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(Y), Y, fl), fl)


def sp(x, y):
    return np.nan if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12 else float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def icc(F):
    S = F.shape[1]; msb = S * F.mean(1).var(ddof=1); msw = F.var(1, ddof=1).mean(); sb = max((msb - msw) / S, 0)
    return sb / (sb + msw + 1e-12)


def measure(Z, reps):
    """Z: pool x seeds (seeds free to use). Returns icc, one-run rank vs truth, inflation best-of-16 on one run."""
    C, S = Z.shape; rk, cu = [], []
    for _ in range(reps):
        perm = rng.permutation(S); A, B = perm[: S // 2], perm[S // 2:]; truth = Z[:, B].mean(1); scale = np.percentile(truth, 95) - np.median(truth)
        rk.append(sp(Z[:, A[0]], truth))
        if scale > 1e-9 and C >= 16:
            idx = rng.choice(C, 16, replace=False); b = idx[np.argmax(Z[idx, A[0]] + 1e-12 * rng.standard_normal(16))]; cu.append((Z[b, A[0]] - truth[b]) / scale)
    return icc(Z), float(np.nanmean(rk)) if np.isfinite(rk).any() else np.nan, float(np.mean(cu)) if cu else np.nan


def one(Y, nP, nsplit, reps):
    C, S = Y.shape
    if C < 64 or np.ptp(Y.mean(1)) < 1e-9: return None
    same = measure(Y[np.argsort(-Y.mean(1))[: C // 4]], nsplit * reps); cf = []
    for _ in range(nsplit):
        perm = rng.permutation(S); P, Q = perm[:nP], perm[nP:]
        top = np.argsort(-Y[:, P].mean(1) + 1e-12 * rng.standard_normal(C))[: C // 4]; cf.append(measure(Y[top][:, Q], reps))
    return same + tuple(float(np.nanmean([c[i] for c in cf])) for i in range(3))


rows = []
for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
    r = one(arl_v2.load(f)[0][:, :, -1], 4, 20, 10)
    if r: rows.append(("RL-1", os.path.basename(f)[:-4]) + r)
for f in rl2_files():
    Y = clip(np.array([np.array(num.findall(s), dtype=float) for s in pd.read_csv(f).performance])); r = one(Y, 20, 20, 10) if Y is not None else None
    if r: rows.append(("RL-2", os.path.basename(f)[:-4]) + r)
for f in sorted(glob.glob(_paths.DATA + "/taskset/*.npz")):
    if f.endswith("sample.npz"): continue
    Y = clip(-np.load(f)["ys"][:, :, -1, 1]); r = one(Y, 2, 10, 4) if Y is not None else None
    if r: rows.append(("SL", os.path.basename(f)[:-4]) + r)
D = pd.DataFrame(rows, columns=["coll", "name", "icc_same", "rank_same", "infl_same", "icc_cross", "rank_cross", "infl_cross"]); D.to_csv("pilots/out/topq_crossfit.csv", index=False)
print("Top quarter of configurations; median over landscapes/tasks. 'same' = pool chosen on the seeds it is measured on (biased toward low reliability); 'cross' = pool chosen on separate seeds (biased toward high reliability when few)")
for c, g in D.groupby("coll"):
    print(f"{c:5s} n={len(g):4d}  reliability same {g.icc_same.median():.2f} cross {g.icc_cross.median():.2f} | one-run rank same {g.rank_same.median():.2f} cross {g.rank_cross.median():.2f} | inflation best-of-16 same {g.infl_same.median():.2f} cross {g.infl_cross.median():.2f}")
