"""Inflation of the tuned score for the small searches papers describe (best of 4, 8, 16 on 1-10 seeds).

Both RL collections; selection on a random half of the seeds, truth = mean of the held-out half. Two units:
the spread between a 95th-percentile and a median configuration, and one seed's standard deviation (pooled
within-configuration, held-out half). Medians over non-constant landscapes, bootstrap clustered by environment.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "pilots")
import arl_v2
num = re.compile(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan|-?inf"); rng = np.random.default_rng(71); R = 300
def clip(Y):
    v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(Y), Y, fl), fl)
def run(Y, nsel):
    C, S = Y.shape; out = {}
    if np.ptp(Y.mean(1)) < 1e-9: return None
    for _ in range(R):
        perm = rng.permutation(S); A, B = perm[: S // 2], perm[S // 2:]; truth = Y[:, B].mean(1)
        scale = np.percentile(truth, 95) - np.median(truth) + 1e-12; sd = np.sqrt(Y[:, B].var(1, ddof=1).mean()) + 1e-12
        for k in (4, 8, 16):
            idx = rng.choice(C, k, replace=False)
            for n in nsel:
                X = Y[idx][:, A[:n]]; b = np.argmax(X.mean(1)); d = X[b].mean() - truth[idx[b]]
                out.setdefault((k, n), []).append((d / scale, d / sd))
    return {key: (float(np.mean([a[0] for a in v])), float(np.mean([a[1] for a in v]))) for key, v in out.items()}
res = {"RL-1": [], "RL-2": []}
for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
    res["RL-1"].append((os.path.basename(f)[:-4].rsplit("_", 1)[0], run(arl_v2.load(f)[0][:, :, -1], (1, 3, 5))))
for f in __import__('rl2_files').rl2_files():
    d = pd.read_csv(f); r = run(clip(np.array([np.array(num.findall(s), dtype=float) for s in d.performance])), (1, 3, 5, 10))
    if r: res["RL-2"].append((os.path.basename(f)[:-4].split("_", 1)[1], r))
brng = np.random.default_rng(5); summary = {}
def ci(rows, key, j):
    env = np.array([e for e, _ in rows]); v = np.array([r[key][j] for _, r in rows]); envs = sorted(set(env)); b = []
    for _ in range(2000):
        idx = np.concatenate([np.where(env == envs[i])[0] for i in brng.choice(len(envs), len(envs))]); b.append(np.median(v[idx]))
    return [float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
for name, rows in res.items():
    for k in (4, 8, 16):
        for n in ((1, 3, 5) if name == "RL-1" else (1, 3, 5, 10)):
            a, b = ci(rows, (k, n), 0), ci(rows, (k, n), 1); summary[f"{name}|k{k}|n{n}"] = {"spread_units": a, "seed_sd_units": b}
            print(f"  {name} best of {k:>2} on {n:>2} seed(s): %.2f [%.2f, %.2f]  ||  %.2f [%.2f, %.2f]" % (*a, *b))
json.dump(summary, open("pilots/out/small_search.json", "w"), indent=1)
