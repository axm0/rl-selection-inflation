"""Separate check, statements (c) and (d): per-landscape quantities on RL-2 with own loader and explicit loops.
Protocol (paper Sections 4 and 5): per repetition one seed permutation; 20 non-truth seeds, 30 truth seeds. Search = best
of k on the first n non-truth seeds (shared indices); fresh = the winner's next n non-truth seeds; pooled = the 2n.
Per landscape and cell: MSE of naive / fresh / pooled against the 30-seed truth mean; coverage of the nominal 95%
t-interval on the n selection seeds (with selection) and on the n fresh seeds of the same winner (without selection).
usage: a6_cd.py [seed] [R]
"""
import json, math, sys, time
import numpy as np
from scipy import stats
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_load, a6_core as co

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1; R = int(sys.argv[2]) if len(sys.argv) > 2 else 60000
KS = (4, 8, 16); NS = (3, 5); NPOOL = 20; CH = 5000; NB = 20; T0 = time.time()
L = a6_load.load("RL-2"); out = []
for li, (name, env, algo, Y) in enumerate(L):
    rng = np.random.default_rng([SEED, 63, li]); C, S = Y.shape; tol = 1e-9 * np.ptp(Y); sdp = math.sqrt(Y.var(1, ddof=1).mean()); acc = {}
    for c0 in range(0, R, CH):
        cf = co.draw_cfgs(rng, CH, C, 16); sp = co.draw_seeds(rng, CH, S); G = Y[cf[:, :, None], sp[:, None, :]]; r = np.arange(CH)
        for n in NS:
            X = G[:, :, :n].mean(2); tc = stats.t.ppf(0.975, n - 1)
            for k in KS:
                w = co.first_max(X[:, :k], tol); g = G[r, w]; T = g[:, NPOOL:].mean(1)
                xs = g[:, :n]; xf = g[:, n:2 * n]; x = xs.mean(1); f = xf.mean(1); p = g[:, :2 * n].mean(1)
                hs = tc * xs.std(1, ddof=1) / math.sqrt(n); hf = tc * xf.std(1, ddof=1) / math.sqrt(n)
                v = {"q_naive": (x - T) ** 2, "q_fresh": (f - T) ** 2, "q_pool": (p - T) ** 2, "c_sel": (np.abs(x - T) <= hs + tol).astype(float), "c_unsel": (np.abs(f - T) <= hf + tol).astype(float),
                     "e_naive": x - T}
                for a, b in v.items(): acc.setdefault((k, n, a), []).append(b)
    rec = {"name": name, "env": env, "algo": algo, "sd_pool": sdp, "cells": {}}
    for k in KS:
        for n in NS:
            g = lambda a: np.concatenate(acc[(k, n, a)]); c = {}
            qn, qf, qp, cs, cu = g("q_naive"), g("q_fresh"), g("q_pool"), g("c_sel"), g("c_unsel")
            bm = lambda x: np.array([z.mean() for z in np.array_split(x, NB)]); se = lambda b: float(b.std(ddof=1) / math.sqrt(NB))
            c["rmse_naive"] = math.sqrt(qn.mean()) / sdp; c["rmse_fresh"] = math.sqrt(qf.mean()) / sdp; c["rmse_pool"] = math.sqrt(qp.mean()) / sdp
            c["Q1"] = c["rmse_fresh"] - c["rmse_naive"]; c["Q1_se"] = se(np.sqrt(bm(qf)) - np.sqrt(bm(qn))) / sdp
            c["Q2"] = c["rmse_pool"] - c["rmse_naive"]; c["Q2_se"] = se(np.sqrt(bm(qp)) - np.sqrt(bm(qn))) / sdp
            c["Q3"] = c["rmse_pool"] - c["rmse_fresh"]; c["Q3_se"] = se(np.sqrt(bm(qp)) - np.sqrt(bm(qf))) / sdp
            c["c_sel"] = float(cs.mean()); c["c_unsel"] = float(cu.mean()); c["Q4"] = c["c_unsel"] - 0.95; c["Q4_se"] = se(bm(cu))
            c["Q5"] = c["c_sel"] - c["c_unsel"]; c["Q5_se"] = se(bm(cs - cu)); c["bias_naive"] = float(g("e_naive").mean()) / sdp
            rec["cells"][f"{k}|{n}"] = c
    out.append(rec); print(name, "%.0fs" % (time.time() - T0), {a: round(rec["cells"]["16|3"][a], 4) for a in ("Q1", "Q5", "Q5_se", "c_sel", "c_unsel")}, flush=True)
json.dump(out, open(f"{a6_load.SCR}/a6_cd_s{SEED}.json", "w"), indent=1)
