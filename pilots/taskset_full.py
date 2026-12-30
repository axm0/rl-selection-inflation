"""R3 preview: do the RL tuning findings carry over to supervised optimizer tuning? (TaskSet sample)

80 randomly chosen TaskSet tasks, one optimizer family (8-parameter Adam, 1,000 configurations x 5 replicas,
loss curves every 200 steps for 10,000 steps). Score = negative validation loss, clipped at a robust floor.
Each repetition: 3 replicas for selection, 2 held out as truth. Same definitions as arl_v2.py.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import glob, json, os
import numpy as np
from scipy.stats import rankdata
rng = np.random.default_rng(41); R = 40

def load(f):
    y = np.load(f)["ys"][:, :, :, 1]                    # (configs, replicas, 51 steps), validation loss
    Y = -y[:, :, 5::5]                                    # 10 evenly spaced checkpoints (steps 1000..10000)
    v = Y[np.isfinite(Y)]
    if v.size == 0: return None
    q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(Y), Y, fl), fl)

def sp(x, y):
    return np.nan if np.ptp(x) < 1e-12 or np.ptp(y) < 1e-12 else float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])

res = {}
for f in sorted(glob.glob(_paths.DATA + "/taskset/*.npz")):
    if f.endswith("sample.npz"): continue
    Y = load(f)
    if Y is None or np.ptp(Y[:, :, -1].mean(1)) < 1e-9: continue
    C, S, T = Y.shape; o = {}
    acc = {}
    for _ in range(R):
        perm = rng.permutation(S); A, B = perm[:3], perm[3:]
        truth = Y[:, B, -1].mean(1); pr = (rankdata(truth) - 1) / (C - 1)
        scale = np.percentile(truth, 95) - np.median(truth) + 1e-12
        acc.setdefault("rel", []).append(sp(Y[:, A[:2], -1].mean(1), truth))
        for t in (0, 2, 4, 9):
            acc.setdefault(f"B_t{t+1}", []).append(sp(Y[:, A[0], t], truth))
        order = rng.permutation(C)
        for k in (16, 64, 256):
            idx = order[:k]
            for n in (1, 2, 3):
                X = Y[idx][:, A[:n], -1]; pick = np.argmax(X.mean(1)); tr = truth[idx[pick]]
                acc.setdefault(f"C_k{k}_n{n}_naive", []).append((X[pick].mean() - tr) / scale)
                if n > 1:
                    loso = np.mean([X[np.argmax(np.delete(X, j, 1).mean(1)), j] for j in range(n)])
                    acc.setdefault(f"C_k{k}_n{n}_loso", []).append((loso - tr) / scale)
        for Bud in (15, 30, 60, 120, 240):
            for n in (1, 2, 3):
                idx = order[: Bud // n]
                acc.setdefault(f"D_B{Bud}_n{n}", []).append(pr[idx[np.argmax(Y[idx][:, A[:n], -1].mean(1))]])
            k0 = min(C, int(Bud / (0.1 + 0.2 / 3 + 0.7 / 9))); idx = order[:k0]
            for r in (1, 3):
                idx = idx[np.argsort(-Y[idx, A[0], r - 1])[: max(1, len(idx) // 3)]]
            acc.setdefault(f"E_B{Bud}_SH3", []).append(pr[idx[np.argmax(Y[idx, A[0], -1])]])
    res[os.path.basename(f)[:-4]] = {k: float(np.nanmean(v)) for k, v in acc.items()}
json.dump(res, open("pilots/out/taskset_full.json", "w"))
names = list(res); fam = np.array([n.split("_")[0] for n in names]); fams = sorted(set(fam)); brng = np.random.default_rng(5)
def ci(fn, stat=np.nanmedian):
    v = np.array([fn(res[n]) for n in names], float); b = []
    for _ in range(2000):
        idx = np.concatenate([np.where(fam == fams[i])[0] for i in brng.choice(len(fams), len(fams))]); b.append(stat(v[idx]))
    return stat(v), np.nanpercentile(b, 2.5), np.nanpercentile(b, 97.5)
f3 = lambda t: "%.2f [%.2f, %.2f]" % t
print(f"{len(names)} tasks in {len(fams)} families; intervals clustered by family")
print("truth reliability (2 replicas vs 2 held out): " + f3(ci(lambda r: r["rel"])))
print("B. one-replica configuration rank vs truth: " + " | ".join(f"{10*t}% " + f3(ci(lambda r, t=t: r[f"B_t{t}"])) for t in (1, 3, 5, 10)))
print("C. optimism of the tuned validation score (median [CI])")
for k in (16, 64, 256):
    print(f"   best of {k}: 1 replica " + f3(ci(lambda r: r[f"C_k{k}_n1_naive"])) + " | 2: naive " + f3(ci(lambda r: r[f"C_k{k}_n2_naive"])) + " LOSO " + f3(ci(lambda r: r[f"C_k{k}_n2_loso"])) + " | 3: naive " + f3(ci(lambda r: r[f"C_k{k}_n3_naive"])) + " LOSO " + f3(ci(lambda r: r[f"C_k{k}_n3_loso"])))
print("D/E. percentile rank of chosen configuration: 1 replica, then differences [CI] (means)")
for Bud in (15, 30, 60, 120, 240):
    print(f"   budget {Bud}: 1 replica " + f3(ci(lambda r: r[f"D_B{Bud}_n1"], np.nanmean)) + " | 2 replicas %+.3f [%+.3f, %+.3f]" % ci(lambda r: r[f"D_B{Bud}_n2"] - r[f"D_B{Bud}_n1"], np.nanmean) + " | 3 replicas %+.3f [%+.3f, %+.3f]" % ci(lambda r: r[f"D_B{Bud}_n3"] - r[f"D_B{Bud}_n1"], np.nanmean) + " | successive halving %+.3f [%+.3f, %+.3f]" % ci(lambda r: r[f"E_B{Bud}_SH3"] - r[f"D_B{Bud}_n1"], np.nanmean))
