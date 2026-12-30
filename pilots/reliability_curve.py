"""Control 1(b): is the domain the variable, or the reliability of a single run?

For every landscape/task in the three datasets (all configurations, and top quartile), compute the intraclass
correlation of one run (ICC), the one-run ranking's Spearman with held-out truth, and the optimism of best-of-16
on one run. Then bin by ICC and compare RL with supervised tasks inside each bin.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import glob, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "pilots")
import arl_v2
from scipy.stats import rankdata
num = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan|-?inf")
rng = np.random.default_rng(51); R = 40

def clip(Y):
    v = Y[np.isfinite(Y)]
    if v.size == 0: return None
    q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(Y), Y, fl), fl)

def sp(x, y):
    return np.nan if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12 else float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])

def stats(Y):
    C, S = Y.shape
    if C < 20 or np.ptp(Y.mean(1)) < 1e-9: return None
    msb = S * Y.mean(1).var(ddof=1); msw = Y.var(1, ddof=1).mean(); sb = max((msb - msw) / S, 0)
    icc = sb / (sb + msw + 1e-12); rk, cu = [], []
    for _ in range(R):
        perm = rng.permutation(S); A, B = perm[: S // 2], perm[S // 2:]
        truth = Y[:, B].mean(1); scale = np.percentile(truth, 95) - np.median(truth)
        rk.append(sp(Y[:, A[0]], truth))
        if scale > 1e-9:
            idx = rng.choice(C, 16, replace=False); b = idx[np.argmax(Y[idx, A[0]])]
            cu.append((Y[b, A[0]] - truth[b]) / scale)
    return icc, float(np.nanmean(rk)), float(np.mean(cu)) if cu else np.nan
rows = []
def add(dom, name, Y):
    if Y is None: return
    top = np.argsort(-Y.mean(1))[: Y.shape[0] // 4]
    for pool, Z in (("all", Y), ("topq", Y[top])):
        s = stats(Z)
        if s is not None: rows.append((dom, name, pool) + s)
for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
    add("RL", os.path.basename(f)[:-4], arl_v2.load(f)[0][:, :, -1])
for f in __import__('rl2_files').rl2_files():
    d = pd.read_csv(f); add("RL", "r50_" + os.path.basename(f)[:-4], clip(np.array([np.array(num.findall(s), dtype=float) for s in d.performance])))
for f in sorted(glob.glob(_paths.DATA + "/taskset/*.npz")):
    if not f.endswith("sample.npz"):
        add("SL", os.path.basename(f)[:-4], clip(-np.load(f)["ys"][:, :, -1, 1]))
D = pd.DataFrame(rows, columns=["domain", "name", "pool", "icc", "rank", "curse"]); D.to_csv("pilots/out/reliability_curve.csv", index=False)
bins = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.97, 1.0001]
D["bin"] = pd.cut(D.icc, bins, right=False)
print("rows:", D.groupby(["domain", "pool"]).size().to_dict())
print("\nmedian one-run rank vs truth (n) by ICC bin, pools combined")
print(D.pivot_table(index="bin", columns="domain", values="rank", aggfunc=lambda v: f"{np.nanmedian(v):.2f} ({len(v)})", observed=True).to_string())
print("\nmedian optimism of best-of-16 on one run (n) by ICC bin, pools combined")
print(D.pivot_table(index="bin", columns="domain", values="curse", aggfunc=lambda v: f"{np.nanmedian(v):.2f} ({len(v)})", observed=True).to_string())
from scipy.stats import spearmanr
for dom in ("RL", "SL"):
    d = D[D.domain == dom].dropna()
    print(f"{dom}: Spearman(ICC, one-run rank) = {spearmanr(d.icc, d['rank'])[0]:.2f}; Spearman(ICC, optimism) = {spearmanr(d.icc, d.curse)[0]:.2f}; n = {len(d)}")
# does a curve fitted on supervised tasks predict RL landscapes?
sl, rl = D[D.domain == "SL"].dropna(), D[D.domain == "RL"].dropna()
grid = np.linspace(0, 1, 21)
def binned_predict(train, x, col):
    idx = np.clip(np.digitize(train.icc, grid) - 1, 0, 19); med = pd.Series(train[col].values).groupby(idx).median()
    xi = np.clip(np.digitize(x, grid) - 1, 0, 19)
    return np.array([med.get(i, np.nan) for i in xi])
for col in ("rank", "curse"):
    p = binned_predict(sl, rl.icc.values, col); ok = np.isfinite(p)
    print(f"RL {col}: predicted from the supervised curve at the same ICC, median abs error {np.nanmedian(np.abs(p[ok] - rl[col].values[ok])):.2f} over {ok.sum()} of {len(rl)} RL rows; median signed error (RL minus prediction) {np.nanmedian(rl[col].values[ok] - p[ok]):+.2f}")
