"""Do the search-strategy conclusions on RL-1 depend on scoring the chosen configuration by percentile rank?

Repeats the seeds-per-configuration and successive-halving comparisons of arl_v2.py with three scores of the chosen
configuration c (truth = mean final return of 5 held-out seeds):
   rank      percentile rank of truth[c] among all 256 (what the original analysis uses)
   norm      (truth[c] - median) / (95th percentile - median), clipped to [-1, 1.5]; return-scaled
   top10     1 if c is among the best 10% of configurations by truth, else 0
Same permutation and seed split for every strategy in a repetition; bootstrap over environments.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, sys
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, "pilots")
from arl_v2 import load

rng = np.random.default_rng(31); R = 300; PER = 0.1 + 0.2 / 3 + 0.7 / 9; res = {}
for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
    name = os.path.basename(f)[:-4]; Y, _, _ = load(f); C, S, T = Y.shape
    if np.ptp(Y[:, :, -1]) < 1e-12: continue
    acc = {}
    for _ in range(R):
        perm = rng.permutation(S); A = perm[: S // 2]; truth = Y[:, perm[S // 2:], -1].mean(1); order = rng.permutation(C)
        med, p95 = np.median(truth), np.percentile(truth, 95)
        sc = {"rank": (rankdata(truth) - 1) / (C - 1), "norm": np.clip((truth - med) / (p95 - med + 1e-12), -1, 1.5), "top10": (truth >= np.percentile(truth, 90)).astype(float)}
        for B in (15, 30, 60):
            picks = {f"RS{n}": order[: B // n][np.argmax(Y[order[: B // n]][:, A[:n], -1].mean(1))] for n in (1, 2, 3, 5)}
            idx = order[: int(B / PER)]
            for r in (1, 3):
                idx = idx[np.argsort(-Y[idx, A[0], r - 1], kind="stable")[: max(1, len(idx) // 3)]]
            picks["SH3"] = idx[np.argmax(Y[idx, A[0], -1])]
            for k, c in picks.items():
                for m, v in sc.items():
                    acc.setdefault(f"{B}|{k}|{m}", []).append(v[c])
    res[name] = {k: float(np.mean(v)) for k, v in acc.items()}
json.dump(res, open("pilots/out/metric_robustness.json", "w"), indent=1)
names = list(res); env = np.array([n.rsplit("_", 1)[0] for n in names]); envs = sorted(set(env)); brng = np.random.default_rng(9)

def ci(v):
    v = np.asarray(v); b = []
    for _ in range(4000):
        pick = brng.choice(len(envs), len(envs)); idx = np.concatenate([np.where(env == envs[i])[0] for i in pick]); b.append(v[idx].mean())
    return "%+.3f [%+.3f, %+.3f]" % (v.mean(), *np.percentile(b, [2.5, 97.5]))

print(f"{len(names)} landscapes; differences from one-seed random search")
for m in ("rank", "norm", "top10"):
    print(f"\nscore = {m}")
    for B in (15, 30, 60):
        base = np.array([res[n][f"{B}|RS1|{m}"] for n in names])
        print(f"  budget {B}: RS1 level {base.mean():.3f} | " + " | ".join(f"{k} {ci(np.array([res[n][f'{B}|{k}|{m}'] for n in names]) - base)}" for k in ("RS2", "RS5", "SH3")))
