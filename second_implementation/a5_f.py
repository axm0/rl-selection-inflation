"""Separate check, statement (f): seed-index main effect (own permutation test) and shared-seed against own-seed inflation.
Permutation: the seed positions are permuted independently within every configuration (row); statistic = two-way F for the column factor.
Also a rank version (values replaced by within-row ranks: a Friedman-type statistic) as a check against outliers and floor values.
Inflation: main design. Seeds split into halves A (selection) and B (truth). shared = all configurations on the same n seeds of A;
own = each configuration on its own n seeds of A. Same halves for both designs.
Usage: a5_f.py <RL-1|RL-2>"""
import itertools, json, math, sys
import numpy as np
from scipy.stats import rankdata
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
c.need_cache()
coll = sys.argv[1]; log = c.Log(c.SC + f"/a5_f_{coll}.log"); NP = 2000; KS = (4, 8, 16, 64); NS = (1, 3, 5); L = c.load(coll); res = []

def Fstat(colmeans, g, ssw, C, S):
    ss = C * ((colmeans - g) ** 2).sum(-1); return (ss / (S - 1)) / ((ssw - ss) / ((C - 1) * (S - 1)))

def ptest(Y, rng):
    C, S = Y.shape; g = Y.mean(); ssw = ((Y - Y.mean(1, keepdims=True)) ** 2).sum(); obs = Fstat(Y.mean(0), g, ssw, C, S); ge = 0; nul = []
    for _ in range(NP // 100):
        Yp = rng.permuted(np.broadcast_to(Y, (100, C, S)).copy(), axis=2); f = Fstat(Yp.mean(1), g, ssw, C, S); ge += int((f >= obs).sum()); nul.append(f)
    ms_err = (ssw - C * ((Y.mean(0) - g) ** 2).sum()) / ((C - 1) * (S - 1)); ms_seed = C * ((Y.mean(0) - g) ** 2).sum() / (S - 1); v = max((ms_seed - ms_err) / C, 0)
    return float(obs), (1 + ge) / (NP + 1), float(v / (v + ms_err)) if v + ms_err > 0 else float("nan"), float(np.percentile(np.concatenate(nul), 95))

for li, (name, env, Y) in enumerate(L):
    rng = np.random.default_rng([56, li, coll == "RL-2"]); C, S = Y.shape; nA = S // 2; tol = 1e-9 * np.ptp(Y); sd = c.pooled_sd(Y)
    F, p, share, n95 = ptest(Y, rng); Fr, pr, _, _ = ptest(rankdata(Y, axis=1), rng)
    varying = Y.std(1) > 0; Fv, pv = (float("nan"), float("nan"))
    r = {"name": name, "env": env, "F": F, "p": p, "share": share, "null95": n95, "F_rank": Fr, "p_rank": pr, "infl": {}}
    cm = Y.mean(0); z = (cm - cm.mean()) / cm.std(ddof=1); r["colmean_z_extreme"] = [int(np.argmax(np.abs(z))), float(z[np.argmax(np.abs(z))])]
    for n in NS:
        if coll == "RL-1":
            halves = [np.array(A) for A in itertools.combinations(range(S), nA)]; RO = 40; sh = {k: [] for k in KS}; ow = {k: [] for k in KS}
            for A in halves:
                B = np.array([x for x in range(S) if x not in A]); T = Y[:, B].mean(1); sub = np.array(list(itertools.combinations(A, n)))
                X = Y[:, sub].mean(2).T; o = c.exact_k(X, {"d": X - T[None]}, KS, rng, tol)
                own = A[np.argsort(rng.random((RO, C, nA)), 2)[:, :, :n]]; Xo = Y[np.arange(C)[None, :, None], own].mean(2); oo = c.exact_k(Xo, {"d": Xo - T[None]}, KS, rng, tol)
                for k in KS: sh[k].append(o[k]["d"].mean()); ow[k].append(oo[k]["d"])
            for k in KS:
                M = np.stack(ow[k]); b = np.array([x.mean() for x in np.array_split(M.mean(0), 10)])
                r["infl"][f"k{k}_n{n}"] = {"shared": float(np.mean(sh[k]) / sd), "own": float(M.mean() / sd), "diff_se": float(b.std(ddof=1) / math.sqrt(10) / sd)}
        else:
            R = 2400; perm = np.argsort(rng.random((R, S)), 1); A, B = perm[:, :nA], perm[:, nA:]; dsh = {k: [] for k in KS}; dow = {k: [] for k in KS}
            for c0 in range(0, R, 200):
                a = A[c0:c0 + 200]; b = B[c0:c0 + 200]; T = Y[:, b].mean(2).T; X = Y[:, a[:, :n]].mean(2).T; o = c.exact_k(X, {"d": X - T}, KS, rng, tol)
                own = np.take_along_axis(np.broadcast_to(a[:, None, :], (len(a), C, nA)), np.argsort(rng.random((len(a), C, nA)), 2)[:, :, :n], 2); Xo = Y[np.arange(C)[None, :, None], own].mean(2); oo = c.exact_k(Xo, {"d": Xo - T}, KS, rng, tol)
                for k in KS: dsh[k].append(o[k]["d"]); dow[k].append(oo[k]["d"])
            for k in KS:
                s_ = np.concatenate(dsh[k]); o_ = np.concatenate(dow[k]); b = np.array([x.mean() for x in np.array_split(o_ - s_, 20)])
                r["infl"][f"k{k}_n{n}"] = {"shared": float(s_.mean() / sd), "own": float(o_.mean() / sd), "diff_se": float(b.std(ddof=1) / math.sqrt(20) / sd)}
    res.append(r); log(f"{li:2d} {name:36s} F {F:7.2f} p {p:.4f} share {share * 100:5.2f}% null95F {n95:.2f} | rank F {Fr:6.2f} p {pr:.4f} | k16n3 shared {r['infl']['k16_n3']['shared']:.3f} own {r['infl']['k16_n3']['own']:.3f} (se diff {r['infl']['k16_n3']['diff_se']:.3f})  t={c.time.time() - c.T0:.0f}s")
json.dump(res, open(c.SC + f"/a5_f_{coll}.json", "w"), indent=1)
p = np.array([r["p"] for r in res]); pr = np.array([r["p_rank"] for r in res]); F = np.array([r["F"] for r in res]); sh = np.array([r["share"] for r in res])
def holm(p):
    ps = np.sort(p); rej = 0
    for i, x in enumerate(ps):
        if x <= 0.05 / (len(ps) - i): rej += 1
        else: break
    return rej
log(f"\n{coll}: F median {np.median(F):.2f} (q {np.percentile(F, 25):.2f} to {np.percentile(F, 75):.2f}; max {F.max():.1f}); share F>2 {np.mean(F > 2) * 100:.0f}%; share median {np.median(sh) * 100:.2f}% max {sh.max() * 100:.1f}%")
log(f"{coll}: permutation p < 0.05 in {(p < 0.05).sum()} of {len(p)}; Holm {holm(p)}; at minimum p {(p <= 1 / (NP + 1) + 1e-12).sum()}.  Rank version: p < 0.05 in {(pr < 0.05).sum()}; Holm {holm(pr)}")
log(f"{coll}: not significant: " + ", ".join(f"{r['name']} (p={r['p']:.3f})" for r in res if r["p"] >= 0.05))
log(f"\n{coll} inflation, shared vs own: cell | collection median shared, own, ratio of medians | median of per-landscape own/shared, max | landscapes differing by > 3 se and > 5%")
for k in KS:
    for n in NS:
        key = f"k{k}_n{n}"; s_ = np.array([r["infl"][key]["shared"] for r in res]); o_ = np.array([r["infl"][key]["own"] for r in res]); se = np.array([r["infl"][key]["diff_se"] for r in res])
        log(f"{key:8s} | {np.median(s_):.3f} {np.median(o_):.3f} {np.median(o_) / np.median(s_):.3f} | {np.median(o_ / s_):.3f} {np.max(o_ / s_):.2f} | {int(((np.abs(o_ - s_) > 3 * se) & (np.abs(o_ / s_ - 1) > 0.05)).sum())}")
log("done", round(c.time.time() - c.T0), "s")
