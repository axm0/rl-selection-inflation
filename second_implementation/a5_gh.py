"""Separate check, statements (g) and (h),  RL-2. Protocol of Section 3.4 / rev6 D: each repetition permutes the 50 seeds; the first 20 are
non-truth seeds, the last 30 are truth. Search on the first n; m fresh seeds are the next m; interval 'without selection' on seeds [n, 2n).
All configurations share the permutation. EXACT = draw of k integrated with own weights; EXPLICIT = search loop with random k-subsets (MX per
repetition). Coverage: |estimate - truth mean| <= t * sd / sqrt(n); a zero-width interval covers only if the error is zero (to 1e-9 of range).
Normal data: a synthetic landscape of the same size per batch, means N(0, icc), noise N(0, 1 - icc).
Usage: a5_gh.py <part 0..3 of 4>   (landscapes li % 4 == part)"""
import json, math, sys
import numpy as np
from scipy.stats import t as tdist
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
c.need_cache()
part = int(sys.argv[1]); log = c.Log(c.SC + f"/a5_gh_{part}.log"); NB = 12; RB = 800; MX = 30
EQ = {"43": ((16, 2, 11), (8, 4, 11)), "55": ((16, 3, 7), (8, 6, 7)), "43draft": ((16, 2, 11), (8, 5, 3))}
COV = [(k, n) for k in (4, 8, 16) for n in (3, 5)]
tc = {n: float(tdist.ppf(0.975, n - 1)) for n in (2, 3, 4, 5, 6)}

def block(Y, rng, tol, explicit):
    C, S = Y.shape; perm = np.argsort(rng.random((RB, S)), 1); Yp = Y[:, perm].transpose(1, 0, 2)          # (RB, C, 50)
    T = Yp[:, :, 20:].mean(2); out = {}
    need_n = sorted({n for _, n in COV} | {n for a in EQ.values() for (_, n, _) in a})
    for n in need_n:
        Xs = Yp[:, :, :n]; x = Xs.mean(2); e = x - T; vals = {}
        if (4, n) in COV:
            hw = tc[n] * Xs.std(2, ddof=1) / math.sqrt(n); U = Yp[:, :, n:2 * n]; hu = tc[n] * U.std(2, ddof=1) / math.sqrt(n)
            vals["c_sel"] = (np.abs(e) <= hw + tol).astype(float); vals["c_un"] = (np.abs(U.mean(2) - T) <= hu + tol).astype(float)
        for (k, n2, m) in {a for pair in EQ.values() for a in pair}:
            if n2 != n: continue
            vals[f"qp{m}"] = (Yp[:, :, :n + m].mean(2) - T) ** 2; vals[f"qf{m}"] = (Yp[:, :, n:n + m].mean(2) - T) ** 2; vals[f"T{m}"] = T
        ks = sorted({k for (k, n2) in COV if n2 == n} | {k for pair in EQ.values() for (k, n2, _) in pair if n2 == n})
        o = c.exact_k(x, vals, ks, rng, tol)
        for k in ks:
            for a, v in o[k].items(): out[("ex", k, n, a)] = float(v.mean())
        if explicit:
            for k in ks:
                oe, nv, _, _, _ = c.explicit_k(x, vals, k, MX, rng, tol)
                for a, v in oe.items(): out[("xp", k, n, a)] = v / nv
    return out

L = c.load("RL-2"); res = []
for li, (name, env, Y) in enumerate(L):
    if li % 4 != part: continue
    C, S = Y.shape; tol = 1e-9 * np.ptp(Y); msw, msb, sb2 = c.anova1(Y); icc = sb2 / (sb2 + msw); sd = c.pooled_sd(Y)
    rng = np.random.default_rng([57, li]); real = [block(Y, rng, tol, True) for _ in range(NB)]
    rs = np.random.default_rng([58, li]); syn = []
    for _ in range(NB):
        Ys = math.sqrt(icc) * rs.standard_normal((C, 1)) + math.sqrt(1 - icc) * rs.standard_normal((C, S)); syn.append(block(Ys, rs, 1e-9 * np.ptp(Ys), False))
    r = {"name": name, "env": env, "icc": icc, "sd": sd, "real": {"|".join(map(str, k)): [b[k] for b in real] for k in real[0]}, "normal": {"|".join(map(str, k)): [b[k] for b in syn] for k in syn[0]}}
    res.append(r)
    g = lambda src, *k: np.array(r[src]["|".join(map(str, k))])
    log(f"{li:2d} {name:34s} cov k8n5 with {g('real', 'ex', 8, 5, 'c_sel').mean():.3f} without {g('real', 'ex', 8, 5, 'c_un').mean():.3f} | normal {g('normal', 'ex', 8, 5, 'c_sel').mean():.3f} {g('normal', 'ex', 8, 5, 'c_un').mean():.3f} | pooled rmse (16,2,11) {math.sqrt(g('real', 'ex', 16, 2, 'qp11').mean()) / sd:.3f} (8,4,11) {math.sqrt(g('real', 'ex', 8, 4, 'qp11').mean()) / sd:.3f}  t={c.time.time() - c.T0:.0f}s")
json.dump(res, open(c.SC + f"/a5_gh_{part}.json", "w"))
log("done", round(c.time.time() - c.T0), "s")
