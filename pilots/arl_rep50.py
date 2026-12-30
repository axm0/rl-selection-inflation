"""The same analysis on a second dataset: Risk-aware ARLBench (512 configurations x 50 seeds, final returns, 22 landscapes).

Same definitions as arl_v2.py, with truth = mean over 25 held-out seeds (far more reliable than 5).
Sections: B one-seed configuration ranking; C optimism of tuned scores, naive vs leave-one-seed-out;
D seeds per configuration at a fixed budget, including budgets and seed counts the 10-seed data could not reach.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import sys; sys.path.insert(0, "pilots")
import glob, json, os, re
import numpy as np, pandas as pd
from scipy.stats import rankdata

R = 200
rng = np.random.default_rng(21)
num = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan|-?inf")


def load(f):
    d = pd.read_csv(f)
    Y = np.array([np.array(num.findall(s), dtype=float) for s in d.performance])
    v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); floor = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(Y), Y, floor), floor)


def sp(x, y):
    return np.nan if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12 else float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def analyse(Y):
    C, S = Y.shape; o = {"B": [], "rel": [], "C": {}, "D": {}}
    for _ in range(R):
        perm = rng.permutation(S); A, Bs = perm[: S // 2], perm[S // 2:]
        truth = Y[:, Bs].mean(1); pr = (rankdata(truth) - 1) / (C - 1)
        scale = np.percentile(truth, 95) - np.median(truth) + 1e-12
        o["B"].append(sp(Y[:, A[0]], truth)); o["rel"].append(sp(Y[:, A].mean(1), truth))
        order = rng.permutation(C)
        for k in (16, 64, 256):
            idx = order[:k]
            for n in (1, 2, 3, 5, 10):
                X = Y[idx][:, A[:n]]; pick = np.argmax(X.mean(1)); tr = truth[idx[pick]]
                o["C"].setdefault(f"k{k}_n{n}_naive", []).append((X[pick].mean() - tr) / scale)
                if n > 1:
                    loso = np.mean([X[np.argmax(np.delete(X, j, 1).mean(1)), j] for j in range(n)])
                    o["C"].setdefault(f"k{k}_n{n}_loso", []).append((loso - tr) / scale)
        for Bud in (15, 30, 60, 120, 240):
            for n in (1, 2, 3, 5, 10):
                if Bud // n >= 1 and Bud // n <= C:
                    idx = order[: Bud // n]
                    o["D"].setdefault(f"B{Bud}_n{n}", []).append(pr[idx[np.argmax(Y[idx][:, A[:n]].mean(1))]])
    return {"B": float(np.nanmean(o["B"])), "rel": float(np.nanmean(o["rel"])), "C": {k: float(np.mean(v)) for k, v in o["C"].items()}, "D": {k: float(np.mean(v)) for k, v in o["D"].items()}}


files = __import__('rl2_files').rl2_files()
res = {}
for f in files:
    Y = load(f)
    if np.ptp(Y.mean(1)) < 1e-9:
        continue                                   # constant landscape: every configuration tied
    res[os.path.basename(f)[:-4]] = analyse(Y)
    res[os.path.basename(f)[:-4]]["n_cfg"] = int(Y.shape[0])
json.dump(res, open("pilots/out/arl_rep50.json", "w"))
names = list(res); env = np.array([n.split("_", 1)[1] for n in names]); envs = sorted(set(env)); brng = np.random.default_rng(5)

def ci(fn, stat=np.nanmean):
    v = np.array([fn(res[n]) for n in names], float); b = []
    for _ in range(2000):
        idx = np.concatenate([np.where(env == envs[i])[0] for i in brng.choice(len(envs), len(envs))]); b.append(stat(v[idx]))
    return stat(v), np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)

f3 = lambda t: "%.2f [%.2f, %.2f]" % t
print(f"{len(names)} non-constant landscapes, {len(envs)} environments, {min(res[n]['n_cfg'] for n in names)}-{max(res[n]['n_cfg'] for n in names)} configurations x 50 seeds, {sum(res[n]['n_cfg'] for n in names) * 50} runs")
print("B. one-seed configuration rank vs truth (median): " + f3(ci(lambda r: r["B"], np.nanmedian)) + " | truth reliability " + f3(ci(lambda r: r["rel"], np.nanmedian)))
print("C. optimism of tuned score (median [CI]), units of 95th percentile minus median configuration")
for k in (16, 64, 256):
    print(f"   best of {k}: " + " | ".join(f"{n} seed(s) naive " + f3(ci(lambda r, n=n: r["C"][f"k{k}_n{n}_naive"], np.nanmedian)) + ("" if n == 1 else " LOSO " + f3(ci(lambda r, n=n: r["C"][f"k{k}_n{n}_loso"], np.nanmedian))) for n in (1, 2, 3, 5, 10)))
print("D. seeds per configuration at fixed budget: mean percentile rank with 1 seed, then difference for n seeds [CI]")
for Bud in (15, 30, 60, 120, 240):
    print(f"   budget {Bud}: 1 seed " + f3(ci(lambda r: r["D"][f"B{Bud}_n1"])) + " | " + " | ".join(f"n={n} " + "%+.3f [%+.3f, %+.3f]" % ci(lambda r, n=n: r["D"][f"B{Bud}_n{n}"] - r["D"][f"B{Bud}_n1"]) for n in (2, 3, 5, 10) if f"B{Bud}_n{n}" in res[names[0]]["D"]))
