"""Separate check: summary for (g) and (h) from a5_gh_*.json, against pilots/out/rev6_reporting.json."""
import json, math, sys
import numpy as np
from scipy.stats import binomtest, t as tdist
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
log = c.Log(c.SC + "/a5_gh_sum.log")
R = sorted([r for p in range(4) for r in json.load(open(c.SC + f"/a5_gh_{p}.json"))], key=lambda r: r["name"])
TJ = json.load(open(c.ROOT + "/pilots/out/rev6_reporting.json")); T = {r["name"]: r for r in TJ["per_landscape"]}; names = [r["name"] for r in R]; assert names == sorted(T), "landscape lists differ"
tnames = [r["name"] for r in TJ["per_landscape"]]; env = [r["env"] for r in R]
g = lambda r, src, *k: np.array(r[src]["|".join(map(str, k))]); se = lambda b: b.std(ddof=1) / math.sqrt(len(b))
log(f"{len(R)} landscapes; {len(g(R[0], 'real', 'ex', 8, 5, 'c_sel'))} batches x 800 seed permutations; explicit loop: 30 random k-subsets per permutation")
log("\n(h) coverage of the 95% t-interval against the 30-seed truth, with selection (n selection seeds) and without (n further seeds of the winner)")
log("cell | MAIN: median with / without, landscapes lower with selection | HERE exact-k: median with / without, lower, within 2 MC s.e. of zero, median paired diff [env bootstrap], sign-test p | HERE explicit loop: lower, within 2 s.e. | max |here - main| per landscape (with, without) | NORMAL data here: with / without (exact value), lower")
for k in (4, 8, 16):
    for n in (3, 5):
        key = f"k{k}_n{n}"; ts = np.array([T[x]["real"]["cells"][key]["c_sel"] for x in names]); tu = np.array([T[x]["real"]["cells"][key]["c_unsel"] for x in names])
        ms = np.array([g(r, "real", "ex", k, n, "c_sel").mean() for r in R]); mu = np.array([g(r, "real", "ex", k, n, "c_un").mean() for r in R]); d = ms - mu
        ds = np.array([se(g(r, "real", "ex", k, n, "c_sel") - g(r, "real", "ex", k, n, "c_un")) for r in R])
        xs = np.array([g(r, "real", "xp", k, n, "c_sel").mean() - g(r, "real", "xp", k, n, "c_un").mean() for r in R]); xse = np.array([se(g(r, "real", "xp", k, n, "c_sel") - g(r, "real", "xp", k, n, "c_un")) for r in R])
        ns = np.array([g(r, "normal", "ex", k, n, "c_sel").mean() for r in R]); nu = np.array([g(r, "normal", "ex", k, n, "c_un").mean() for r in R])
        exact = 2 * tdist.cdf(tdist.ppf(0.975, n - 1) / math.sqrt(1 + n / 30), n - 1) - 1; ci = c.cboot(d, env)
        log(f"{key:7s} | {np.median(ts):.3f} / {np.median(tu):.3f}, {(ts < tu).sum()} | {np.median(ms):.3f} / {np.median(mu):.3f}, {(d < 0).sum()}, {(np.abs(d) < 2 * ds).sum()}, {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}], p={binomtest(int((d < 0).sum()), int((d != 0).sum()), 0.5).pvalue:.3f} | {(xs < 0).sum()}, {(np.abs(xs) < 2 * xse).sum()} | {np.abs(ms - ts).max():.4f}, {np.abs(mu - tu).max():.4f} | {np.median(ns):.3f} / {np.median(nu):.3f} ({exact:.3f}), {(ns < nu).sum()}; MC se of a landscape's coverage {np.median([se(g(r, 'real', 'ex', k, n, 'c_sel')) for r in R]):.4f}")
log("   normal data without selection, mean over landscapes: " + ", ".join(f"n={n}: {np.mean([g(r, 'normal', 'ex', 8, n, 'c_un').mean() for r in R]):.4f}" for n in (3, 5)) + "; exact 0.9456 and 0.9379; against the TRUE mean the same interval would give 0.950")
log("   landscapes where selection RAISES coverage by more than 2 points at best of 8 on 5: " + ", ".join(f"{r['name']} {g(r, 'real', 'ex', 8, 5, 'c_sel').mean():.3f}/{g(r, 'real', 'ex', 8, 5, 'c_un').mean():.3f}" for r in R if g(r, 'real', 'ex', 8, 5, 'c_sel').mean() - g(r, 'real', 'ex', 8, 5, 'c_un').mean() > 0.02))
log("\n(g) equal total runs; A = wider search (16 configurations), B = narrower (8). RMSE against the 30-seed truth in pooled seed SDs, A minus B per landscape")
lab = {"43": "43 runs: (16, 2, 11) vs (8, 4, 11), equal m", "55": "55 runs: (16, 3, 7) vs (8, 6, 7), equal m", "43draft": "43 runs: (16, 2, 11) vs (8, 5, 3), the draft's item 5"}
EQ = {"43": ((16, 2, 11), (8, 4, 11)), "55": ((16, 3, 7), (8, 6, 7)), "43draft": ((16, 2, 11), (8, 5, 3))}
for tag, (A, B) in EQ.items():
    for q, nm in (("qp", "pooled report (n + m seeds)"), ("qf", "fresh-only report (m seeds)")):
        def diff(src):
            d = []; s = []
            for r in R:
                a = g(r, "real", src, A[0], A[1], f"{q}{A[2]}"); b = g(r, "real", src, B[0], B[1], f"{q}{B[2]}"); d.append((math.sqrt(a.mean()) - math.sqrt(b.mean())) / r["sd"]); s.append(se(np.sqrt(a) - np.sqrt(b)) / r["sd"])
            return np.array(d), np.array(s)
        d, s = diff("ex"); dx, sx = diff("xp"); ci = c.cboot(d, env)
        tq = TJ["summary"].get(f"D5|{lab[tag]}|{'q_pool' if q == 'qp' else 'q_fresh'}"); td = np.array(tq["per_landscape"])[[tnames.index(x) for x in names]] if tq else None
        log(f"{lab[tag]:58s} {nm:28s} | MAIN: A worse in {int((td > 0).sum())} of 19, median {np.median(td):+.3f} | HERE exact-k: A worse in {(d > 0).sum()} (within 2 MC s.e.: {(np.abs(d) < 2 * s).sum()}), median {ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}], MC se median {np.median(s):.4f} | HERE explicit loop: A worse in {(dx > 0).sum()} (within 2 s.e.: {(np.abs(dx) < 2 * sx).sum()}), median {np.median(dx):+.3f} | max |here - main| {np.abs(d - td).max():.4f}")
        if q == "qp" and tag != "43draft": log("      A better in: " + ", ".join(f"{r['name']} ({x:+.3f}, se {y:.3f})" for r, x, y in zip(R, d, s) if x < 0))
log("   seeds averaged in the pooled report: (16,2,11) 13 vs (8,4,11) 15; (16,3,7) 10 vs (8,6,7) 13")
