"""the order-statistics part of the cost of extra search seeds, and an interval for the break-even budget.

Run:  python -I -B pilots/rev7_seedcost.py [workers, default 2]
Writes pilots/out/rev7_seedcost.log and pilots/out/rev7_seedcost.json.

Setting (Section 6 of an early draft of the paper; rev5_regret.py): at a budget of B full runs, a search with n seeds per configuration
draws k = B // n random configurations and selects the best n-seed mean. V(k, n) = E[truth of the winner].
  cost of n seeds at budget B      cost(n, B) = V(B // n, n) - V(B, 1)          (negative = n seeds select worse)
  order-statistics part            os(n, B)   = V(B // n, inf) - V(B, inf)      (perfect information: fewer draws)
  information part                 info(n, B) = cost(n, B) - os(n, B)           (what the extra seeds buy back)
Seeds per repetition: one random permutation; the first half are the selection side, the second half the TRUTH seeds
(RL-1: 5 / 5, the original truth; RL-2: 25 / 25). A search on n seeds uses the first n selection-side seeds.
V(k, inf) needs the true means, which do not exist; it is bracketed:
  hi   select on the truth seeds themselves and score on them: optimistic, V(k, inf) + (inflation of best-of-k on the
       truth seeds), an excess that grows with k;
  lo   select on ALL selection-side seeds (5 on RL-1, 25 on RL-2) and score on the truth seeds: unbiased for V(k, 5)
       or V(k, 25) <= V(k, inf), a shortfall (selection regret) that grows with k.
  Hence os_hi(n, B) = hi(B // n) - hi(B) overstates the order-statistics cost (too negative) and os_lo = lo(B // n) -
  lo(B) understates it, provided the excess and the shortfall are non-decreasing in k (true in expectation for the
  excess; assumed for the shortfall). The bracket is tight on RL-2 (25 seeds) and wide on RL-1 (5 seeds).
Units (rev5_regret.py): 'sd' = truth / sd_top, sd_top = root mean seed variance of the top quarter of configurations
(by the all-seed mean), all seeds: the paper's "top-quarter seed SD"; 'head' = (truth - median) / (max - median) of the
repetition's truth means; 'rank' = percentile rank of the truth among all configurations.
Ties: uniformly at random, seeded; the draw of k integrated out (rev6_common).
Break-even budget of n seeds against one: the budget at which the collection MEAN of cost(n, B) crosses zero from
below, linear interpolation in log B on the grid BUDGETS; '<10' if it is non-negative at the smallest budget, '>240' if
negative on the whole grid. Interval: environments resampled (4,000 resamples) with the per-landscape Monte Carlo
error added as normal noise; percentiles of the censored values.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, math, sys, zlib
from multiprocessing import Pool
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6
import rev7_common as c7

OUT = "pilots/out/rev7_seedcost"; BUDGETS = (10, 15, 20, 30, 40, 60, 80, 120, 160, 240); NSET = {"RL-1": (1, 2, 3, 5), "RL-2": (1, 2, 3, 5, 10)}
R = 4000; NB = 10; UNITS = ("sd", "head", "rank")


def cost_reps(Y, nsel, ns, budgets, R, rng, sd_unit, chunk=100):
    """Y (C, S). Per repetition one permutation of the S seeds: selection side = first nsel, truth = the rest.
    Returns {(unit, arm, k): (R,)}: expectation over a random k-subset of the winner's truth in that unit, for
    arm = n (selection on the first n selection-side seeds), 'lo' (all selection-side seeds), 'hi' (the truth itself)."""
    C, S = Y.shape; tol = c6.TIE_REL * np.ptp(Y); tot = Y.sum(1); nt = S - nsel
    need = {n: sorted({B // n for B in budgets if 1 <= B // n <= C}) for n in ns}; allk = sorted({k for v in need.values() for k in v})
    W = {k: c6.rank_weights(C, k) for k in allk}; acc = {}
    for r0 in range(0, R, chunk):
        r = min(chunk, R - r0); perm = rng.permuted(np.tile(np.arange(S), (r, 1)), axis=1)
        Ys = Y[:, perm[:, :nsel]].transpose(1, 0, 2); cs = np.cumsum(Ys, 2); T = (tot[None, :] - cs[:, :, -1]) / nt
        med = np.median(T, 1, keepdims=True); mx = T.max(1, keepdims=True); den = np.where(mx - med > 0, mx - med, np.nan)
        U = {"sd": T / sd_unit if sd_unit > 0 else np.full_like(T, np.nan), "head": (T - med) / den, "rank": (stats.rankdata(T, axis=1) - 1) / (C - 1)}
        arms = [(n, cs[:, :, n - 1] / n, need[n]) for n in ns] + [("lo", cs[:, :, -1] / nsel, allk), ("hi", T, allk)]
        for arm, score, kk in arms:
            order = c6.tie_order(score, rng, tol)
            for u, v in U.items():
                sv = np.take_along_axis(v, order, 1)
                for k in kk: acc.setdefault((u, arm, k), []).append(sv @ W[k])
    return {key: np.concatenate(v) for key, v in acc.items()}


def digest(V, ns, budgets, C):
    """cost, os_hi, os_lo and the information part per unit, n and budget, with Monte Carlo s.e. from NB batches."""
    out = {}
    ms = lambda v: (float(np.nanmean(v)), c7.batch_se(v[np.isfinite(v)], NB) if np.isfinite(v).sum() > NB else float("nan"))
    for u in UNITS:
        for B in budgets:
            if B > C: continue
            m, s = ms(V[(u, 1, B)]); out[f"{u}|level|n1|B{B}"] = [m, s]
            for arm in ("lo", "hi"): out[f"{u}|level|{arm}|B{B}"] = list(ms(V[(u, arm, B)]))
            for n in ns:
                if n == 1 or B // n < 1: continue
                k = B // n; cost = V[(u, n, k)] - V[(u, 1, B)]; oh = V[(u, "hi", k)] - V[(u, "hi", B)]; ol = V[(u, "lo", k)] - V[(u, "lo", B)]
                for nm, v in (("cost", cost), ("os_hi", oh), ("os_lo", ol), ("info_hi", cost - oh), ("info_lo", cost - ol)): out[f"{u}|{nm}|n{n}|B{B}"] = list(ms(v))
    return out


def one(args):
    coll, li, name, env, Y = args
    rng = np.random.default_rng([730, li, zlib.crc32(coll.encode())]); C, S = Y.shape; m = Y.mean(1); v = Y.var(1, ddof=1)
    sd_top = float(np.sqrt(v[np.argsort(-m, kind="stable")[: C // 4]].mean())); ns = NSET[coll]
    V = cost_reps(Y, S // 2, ns, BUDGETS, R, rng, sd_top)
    return coll, {"name": name, "env": env, "C": C, "S": S, "sd_top": sd_top, "sd_pooled": float(np.sqrt(v.mean())), "res": digest(V, ns, BUDGETS, C)}


def breakeven(D, budgets):
    """First crossing from negative to non-negative of D over budgets, interpolated in log budget. -inf: already
    non-negative at the first budget; +inf: never."""
    if D[0] >= 0: return -math.inf
    for i in range(1, len(D)):
        if D[i] >= 0:
            a, b = math.log(budgets[i - 1]), math.log(budgets[i]); return math.exp(a + (b - a) * (-D[i - 1]) / (D[i] - D[i - 1]))
    return math.inf


def fmt_be(x, budgets):
    return f"<{budgets[0]}" if x == -math.inf else (f">{budgets[-1]}" if x == math.inf else f"{x:.0f}")


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    log = c6.Log(OUT + ".log"); log(f"rev7_seedcost.py  numpy {np.__version__}; workers {workers}; {R} repetitions per landscape; budgets {BUDGETS}")
    jobs = [(coll, li, name, env, Y) for coll in ("RL-1", "RL-2") for li, (name, env, Y) in enumerate(c7.load(coll))]
    with Pool(workers) as pool: out = pool.map(one, jobs, chunksize=1)
    RES = {coll: [r for c, r in out if c == coll] for coll in ("RL-1", "RL-2")}; SUM = {}
    log(f"computed at {c6.time.time() - c6.T0:.0f}s")
    uname = {"sd": "top-quarter seed SDs", "head": "share of headroom", "rank": "percentile rank"}
    for coll in RES:
        L = RES[coll]; env = [r["env"] for r in L]; ns = NSET[coll]
        g = lambda key: np.array([r["res"].get(key, [np.nan, np.nan])[0] for r in L]); gs = lambda key: np.array([r["res"].get(key, [np.nan, np.nan])[1] for r in L])
        for u in UNITS:
            log(f"\n## {coll}, {uname[u]}: cost of n seeds per configuration against one seed at equal budget, and its order-statistics part. Mean over {len(L)} landscapes [95% interval, environments resampled]; in round brackets the median; n seeds better than one in x landscapes.\n")
            rows = []
            for B in (15, 30, 60, 120, 240):
                for n in ns:
                    if n == 1: continue
                    key = lambda nm: f"{u}|{nm}|n{n}|B{B}"; c = g(key("cost"))
                    if not np.isfinite(c).any(): continue
                    ci = c7.mean_ci(c, env); oh = c7.mean_ci(g(key("os_hi")), env); ol = c7.mean_ci(g(key("os_lo")), env); ih = c7.mean_ci(g(key("info_hi")), env); il = c7.mean_ci(g(key("info_lo")), env)
                    SUM[f"{coll}|{u}|n{n}|B{B}"] = {"cost_mean": ci, "cost_median": float(np.nanmedian(c)), "n_better": int((c > 0).sum()), "os_hi_mean": oh, "os_lo_mean": ol, "info_hi_mean": ih, "info_lo_mean": il,
                                                    "os_hi_median": float(np.nanmedian(g(key("os_hi")))), "os_lo_median": float(np.nanmedian(g(key("os_lo")))), "mcse_landscape_median": float(np.nanmedian(gs(key("cost")))), "mcse_landscape_max": float(np.nanmax(gs(key("cost")))),
                                                    "mcse_of_mean": float(np.sqrt(np.nansum(gs(key("cost")) ** 2)) / len(L))}
                    rows.append([B, n, B // n, f"{c6.fci(ci, '%+.3f')} ({np.nanmedian(c):+.3f})", f"{int((c > 0).sum())} of {len(L)}", c6.fci(ol, "%+.3f"), c6.fci(oh, "%+.3f"), c6.fci(ih, "%+.3f"), c6.fci(il, "%+.3f"),
                                 f"{np.sqrt(np.nansum(gs(key('cost')) ** 2)) / len(L):.4f}"])
            c6.md(log, ["Budget", "Seeds n", "Configurations", "cost(n, B): mean [95%] (median)", "n seeds better", "order-statistics part, lower-magnitude bound (os_lo)", "order-statistics part, upper-magnitude bound (os_hi)", "information part = cost - os_hi", "information part = cost - os_lo", "MC s.e. of the mean cost"], rows)
        # levels: how far the brackets are apart
        log(f"\n{coll}: level of the three arms at 15 runs (mean over landscapes), top-quarter seed SDs below... reported as V; 'hi' - 'lo' is the width of the perfect-information bracket at k configurations:")
        for u in UNITS:
            log("   " + uname[u] + ": " + "; ".join(f"k={B}: one seed {np.nanmean(g(f'{u}|level|n1|B{B}')):+.3f}, lo {np.nanmean(g(f'{u}|level|lo|B{B}')):+.3f}, hi {np.nanmean(g(f'{u}|level|hi|B{B}')):+.3f}" for B in (15, 30, 60)))
        # break-even
        log(f"\n## {coll}: break-even budget of n seeds against one seed (collection mean of the cost crosses zero), grid {BUDGETS}; [95% interval: environments resampled, per-landscape Monte Carlo error added]; share of resamples with no crossing up to {BUDGETS[-1]} runs / already non-negative at {BUDGETS[0]}\n")
        rows = []; rngb = np.random.default_rng(77); cl = np.asarray(env); uniq = sorted(set(cl)); groups = [np.flatnonzero(cl == e) for e in uniq]
        for u in UNITS:
            for n in ns:
                if n == 1: continue
                bud = [B for B in BUDGETS if B // n >= 1 and np.isfinite(g(f"{u}|cost|n{n}|B{B}")).all()]
                if len(bud) < 3: continue
                M = np.stack([g(f"{u}|cost|n{n}|B{B}") for B in bud], 1); Ssd = np.stack([gs(f"{u}|cost|n{n}|B{B}") for B in bud], 1)
                point = breakeven(M.mean(0), bud); bs = []
                for _ in range(4000):
                    idx = np.concatenate([groups[i] for i in rngb.integers(0, len(uniq), len(uniq))]); bs.append(breakeven((M[idx] + Ssd[idx] * rngb.standard_normal(Ssd[idx].shape)).mean(0), bud))
                bs = np.array(bs); lo, hi = np.percentile(bs, [2.5, 97.5], method="nearest")   # +-inf sort correctly as censored values
                SUM[f"{coll}|breakeven|{u}|n{n}"] = {"point": point, "lo": lo, "hi": hi, "share_no_crossing": float((bs == math.inf).mean()), "share_already": float((bs == -math.inf).mean()), "budgets": bud, "mean_cost_by_budget": M.mean(0).tolist()}
                rows.append([uname[u], n, fmt_be(point, bud), f"[{fmt_be(lo, bud)}, {fmt_be(hi, bud)}]", f"{(bs == math.inf).mean():.2f} / {(bs == -math.inf).mean():.2f}", " ".join(f"{B}:{x:+.3f}" for B, x in zip(bud, M.mean(0)))])
        c6.md(log, ["Unit", "Seeds n", "break-even budget", "95% interval", "no crossing / already non-negative", "mean cost by budget"], rows)
    json.dump(c6.jsonable({"settings": {"R": R, "NB": NB, "BUDGETS": BUDGETS, "NSET": NSET}, "per_landscape": RES, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
