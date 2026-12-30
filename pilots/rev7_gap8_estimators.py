"""The reporting estimators of Appendix D.2 rerun in the one protocol of rev6_reporting.py.

Run from the project root (one process):
    python -I -B pilots/rev7_gap8_estimators.py            full run
    python -I -B pilots/rev7_gap8_estimators.py --smoke P  2 blocks, writes P.json / P.log
Writes pilots/out/rev7_gap8_estimators.json and .log.

PROTOCOL (rev6_reporting.py, Section 4 of the paper): RL-2, 19 landscapes in 10 environments. Each repetition permutes
the 50 seeds: 20 non-truth seeds, 30 TRUTH seeds; all configurations share the permutation. A search on n seeds uses
the first n of the 20, the winner's m fresh seeds are the next m. Errors are against the winner's 30-seed truth mean
and include its noise. Unit: the landscape's pooled seed SD (all configurations, all 50 seeds).
DIFFERENCE from rev6_reporting.py: the estimators below need the runs of all k searched configurations, so the draw of
k configurations cannot be integrated out. Every repetition is an EXPLICIT search: k configurations drawn uniformly
without replacement, in random order (the k = 4 search is the first 4 of the 8, of the 16, of the 64).
TIES, one rule everywhere (rev6_common): scores rounded to 1e-9 of the landscape's range; a tie goes to the first
maximum in the random drawing order, which is a uniformly random tie-break. The same rule is used inside
leave-one-seed-out, inside the bootstrap replicates of bbc and for the "better half" of shrink_top.
NORMAL TWINS: the identical code on synthetic landscapes of the same size (normal configuration means, constant
normal noise at the landscape's one-way intraclass correlation over all 50 seeds), a new twin for every block.

ESTIMATORS of the winner's true mean (X = the k x n selection scores; definitions copied from the named scripts, not
changed; a self-check compares each vectorised form here with the original function on tie-free matrices):
  naive                 winner's mean on its n selection seeds
  search alone
    shrink              arl_shrink_v2.shrink: grand mean + B (naive - grand mean), B = sc2 / (sc2 + se2)
    shrink_top          the same with variances and grand mean from the better max(3, k // 2) configurations
    loso                arl_shrink_v2: leave-one-seed-out selection scored on the left-out seed, mean over seeds
    tt                  arl_shrink_v2: Tibshirani-Tibshirani, naive - mean_j [max_c X[c, j] - X[pick, j]]
    bbc                 arl_comparators.bbc: 200 bootstrap replicates of the n seeds, select in-bag, score out-of-bag
    boot_max            arl_comparators.boot_max: 200 replicates, each configuration's n runs resampled, mean of the max
    formula             naive - e_k MSW / sqrt(n max(MSB, MSW)) (rev6_predict.py, practical case, one-way)
  two stages, m fresh seeds, m = n ("_m1") and m = 2n ("_m2")
    fresh, pool         mean of the m fresh seeds; mean of all n + m
    shrink_fresh, ivw, ivw_fv, cu, cu_own      rev5_fresh_seeds.report, called unchanged (cu = umvcue with the search's
                        pooled variance, cu_own with the variance of the winner's own n + m seeds)
boot_max is also scored against the best true mean among the k searched (its stated target), as in arl_comparators.
CELLS: best of 4, 8, 16 on 3 and 5 seeds (the slice of Section 4). Best of 64 is run as a supplementary row because the
Acrobot claim of Appendix D.2 was made there; it is not part of the protocol's slice. Decided before any result.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, math, sys, time
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6
import arl_shrink_v2 as a2
import arl_comparators as ac
import rev5_fresh_seeds as r5

OUT = "pilots/out/rev7_gap8_estimators"
KS = (4, 8, 16, 64); MAIN_KS = (4, 8, 16); NS = (3, 5); NPOOL = 20; NB = 200
N_BLK, R_BLK = 24, 500
SMOKE = len(sys.argv) > 2 and sys.argv[1] == "--smoke"
if SMOKE: N_BLK, OUT = 2, sys.argv[2]
EK = {k: c6.emax(k) for k in KS}
ALONE = ("shrink", "shrink_top", "loso", "tt", "bbc", "boot_max", "formula")
TWO = ("fresh", "pool", "shrink_fresh", "ivw", "ivw_fv", "cu", "cu_own")
ESTS = ("naive",) + ALONE + tuple(f"{e}_m{j}" for j in (1, 2) for e in TWO)
T0 = time.time()


def rnd(x, tol):
    return np.round(x / tol) if tol > 0 else x


def search_estimates(X, tol, rng, k):
    """X: (R, k, n) selection scores, configurations in random drawing order. Returns pick (R,), dict of (R,) estimates,
    and the dict rev5_fresh_seeds.report needs."""
    R, _, n = X.shape; ar = np.arange(R); mu = X.mean(2); q = rnd(mu, tol); pick = np.argmax(q, 1); naive = mu[ar, pick]; Xw = X[ar, pick]
    v = X.var(2, ddof=1); s2 = v.mean(1); se2 = s2 / n; sc2 = np.maximum(mu.var(1, ddof=1) - se2, 0.0); B = sc2 / (sc2 + se2 + 1e-12); gm = mu.mean(1)
    e = {"naive": naive, "shrink": gm + B * (naive - gm)}
    top = np.argsort(-q, 1, kind="stable")[:, :max(3, k // 2)]; mt = np.take_along_axis(mu, top, 1); se2t = np.take_along_axis(v, top, 1).mean(1) / n
    sc2t = np.maximum(mt.var(1, ddof=1) - se2t, 0.0); Bt = sc2t / (sc2t + se2t + 1e-12); e["shrink_top"] = mt.mean(1) + Bt * (naive - mt.mean(1))
    tot = X.sum(2); lo = np.zeros(R)
    for j in range(n):
        pj = np.argmax(rnd((tot - X[:, :, j]) / (n - 1), tol), 1); lo += X[ar, pj, j]
    e["loso"] = lo / n
    e["tt"] = naive - (X.max(1) - Xw).mean(1)
    # bbc: seeds resampled with replacement, select on the in-bag mean, score the selected configuration out-of-bag
    draws = rng.integers(0, n, (R, NB, n)); W = (draws[:, :, :, None] == np.arange(n)).sum(2).astype(float)            # (R, NB, n) counts
    J = np.argmax(rnd(np.einsum("rbn,rkn->rbk", W, X) / n, tol), 2); oob = W == 0; cnt = oob.sum(2); ok = cnt > 0
    L = (np.take_along_axis(X, J[:, :, None], 1) * oob).sum(2) / np.where(ok, cnt, 1)
    nok = ok.sum(1); e["bbc"] = np.where(nok > 0, (L * ok).sum(1) / np.maximum(nok, 1), np.nan)
    # boot_max: every configuration's n runs resampled separately, maximum resampled mean, mean over replicates
    bm = np.empty(R); step = max(1, int(6e6 // (NB * k * n)))                   # in chunks of repetitions, to bound memory
    for r0 in range(0, R, step):
        Xc = X[r0:r0 + step]; dr = rng.integers(0, n, (len(Xc), NB, k, n), dtype=np.uint8)
        bm[r0:r0 + step] = np.take_along_axis(Xc[:, None], dr, 3).mean(3).max(2).mean(1)
    e["boot_max"] = bm
    msw = s2; msb = n * mu.var(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        e["formula"] = naive - np.where(msw > 0, EK[k] * msw / np.sqrt(n * np.maximum(msb, msw)), 0.0)
    sr = dict(pick=pick, naive=naive, xbar2=np.partition(mu, k - 2, axis=1)[:, k - 2], s2=s2, se2=se2, B=B, shrink=e["shrink"], Xw=Xw, n=n)
    return pick, e, sr


def one_block(Yb, rng):
    """One block of R_BLK explicit searches. Returns {(k, n, est): (R,) errors}, {(k, n): (R,) best - winner truth}."""
    C, S = Yb.shape; tol = c6.TIE_REL * np.ptp(Yb); R = R_BLK; ar = np.arange(R); kmax = max(KS)
    perm = rng.permuted(np.tile(np.arange(S), (R, 1)), axis=1); idx = np.argsort(rng.random((R, C)), 1)[:, :kmax]
    Xall = Yb[idx[:, :, None], perm[:, None, :NPOOL]]; T = Yb[idx[:, :, None], perm[:, None, NPOOL:]].mean(2)
    err, gapbest = {}, {}
    for k in KS:
        for n in NS:
            pick, e, sr = search_estimates(Xall[:, :k, :n], tol, rng, k); tr = T[ar, pick]; Fw = Xall[ar, pick, n:]
            for j, m in ((1, n), (2, 2 * n)):
                e2, _ = r5.report(sr, Fw, m)
                for a in TWO: e[f"{a}_m{j}"] = e2["pooled" if a == "pool" else a]
            for a, vv in e.items(): err[(k, n, a)] = vv - tr
            gapbest[(k, n)] = T[:, :k].max(1) - tr
    return err, gapbest


def run(Y, rng, synth_icc=None):
    C, S = Y.shape; acc = {}
    for _ in range(N_BLK):
        Yb = math.sqrt(synth_icc) * rng.standard_normal((C, 1)) + math.sqrt(1 - synth_icc) * rng.standard_normal((C, S)) if synth_icc is not None else Y
        err, gb = one_block(Yb, rng)
        for key, v in err.items():
            acc.setdefault(key + ("e",), []).append(np.nanmean(v)); acc.setdefault(key + ("q",), []).append(np.nanmean(v * v))
        for (k, n), g in gb.items():                       # against the best true mean among the k (boot_max's stated target)
            for a in ("naive", "boot_max"):
                w = err[(k, n, a)] - g; acc.setdefault((k, n, a + "@best", "e"), []).append(w.mean()); acc.setdefault((k, n, a + "@best", "q"), []).append((w * w).mean())
        acc.setdefault("pooled_sd", []).append(math.sqrt(Yb.var(1, ddof=1).mean()))
    return {k: np.array(v) for k, v in acc.items()}


def digest(acc):
    """Block means -> per-landscape values in pooled seed SDs, with Monte Carlo s.e. from the N_BLK blocks."""
    se = lambda b: float(np.std(b, ddof=1) / math.sqrt(len(b))) if len(b) > 1 else float("nan"); sd = float(acc["pooled_sd"].mean()); out = {"pooled_sd": sd, "cells": {}}
    for k in KS:
        for n in NS:
            c = {}; g = lambda a, t: acc[(k, n, a, t)]
            for a in ESTS + ("naive@best", "boot_max@best"):
                c[a] = {"bias": float(g(a, "e").mean() / sd), "bias_se": se(g(a, "e")) / sd, "rmse": float(math.sqrt(g(a, "q").mean()) / sd), "rmse_se": se(np.sqrt(g(a, "q"))) / sd}
                for ref, tag in (("naive", "d_naive"), ("fresh_m1", "d_fresh")):
                    if a in ESTS and a != ref:
                        c[a][tag] = float((math.sqrt(g(a, "q").mean()) - math.sqrt(g(ref, "q").mean())) / sd); c[a][tag + "_se"] = se(np.sqrt(g(a, "q")) - np.sqrt(g(ref, "q"))) / sd
                if a.endswith("_m1") and a != "pool_m1" or a.endswith("_m2") and a != "pool_m2":
                    ref = "pool" + a[-3:]; c[a]["d_pool"] = float((math.sqrt(g(a, "q").mean()) - math.sqrt(g(ref, "q").mean())) / sd); c[a]["d_pool_se"] = se(np.sqrt(g(a, "q")) - np.sqrt(g(ref, "q"))) / sd
            out["cells"][f"k{k}_n{n}"] = c
    return out


def selfcheck(log):
    """The vectorised estimators against the original functions (arl_shrink_v2.estimators, arl_comparators.bbc and
    boot_max, rev5_fresh_seeds.search) on tie-free normal matrices."""
    rng = np.random.default_rng(7080); worst = {a: 0.0 for a in ("naive", "shrink", "shrink_top", "loso", "tt", "bbc", "boot_max", "search")}
    global NB
    for k in KS:
        for n in NS:
            X = rng.standard_normal((6, k, n)) + rng.standard_normal((6, k, 1)); pick, e, sr = search_estimates(X, 0.0, rng, k)
            s5 = r5.search(X)
            for a in ("pick", "naive", "xbar2", "s2", "se2", "B", "shrink"): worst["search"] = max(worst["search"], float(np.abs(np.asarray(s5[a], float) - np.asarray(sr[a], float)).max()))
            for r in range(6):
                p0, e0, _, _ = a2.estimators(X[r]); assert p0 == pick[r]
                for a in ("naive", "shrink", "shrink_top", "loso", "tt"): worst[a] = max(worst[a], abs(e0[a] - e[a][r]))
            # the two bootstrap estimators are random: compare means of 20,000 replicates (original) with 20,000 (here)
            nb0, NB = NB, 20000; ac.NB = 20000; ac.rng = np.random.default_rng(7081 + k + n); _, eb, _ = search_estimates(X[:2], 0.0, rng, k)
            for r in range(2):
                worst["bbc"] = max(worst["bbc"], abs(ac.bbc(X[r])[0] - eb["bbc"][r])); worst["boot_max"] = max(worst["boot_max"], abs(ac.boot_max(X[r]) - eb["boot_max"][r]))
            NB = nb0; ac.NB = 200
    log("self-check, largest absolute difference to the original functions over 8 cells (noise SD 1): " + ", ".join(f"{a} {v:.1e}" for a, v in worst.items())
        + "  [bbc and boot_max: two independent sets of 20,000 bootstrap replicates, expected difference about 0.01]")
    assert max(worst[a] for a in ("naive", "shrink", "shrink_top", "loso", "tt", "search")) < 1e-9 and worst["bbc"] < 0.05 and worst["boot_max"] < 0.05


def main():
    log = c6.Log(OUT + ".log"); log(f"rev7_gap8_estimators.py  numpy {np.__version__}; {N_BLK} blocks x {R_BLK} explicit searches per landscape and data kind; {NB} bootstrap replicates; ties: first maximum of a random order after rounding to {c6.TIE_REL:g} of the range; one process")
    selfcheck(log)
    L = c6.load("RL-2"); res = []
    for li, (name, env, Y) in enumerate(L):
        icc = c6.anova1(Y)["icc"]; real = digest(run(Y, np.random.default_rng([708, li]))); syn = digest(run(Y, np.random.default_rng([709, li]), synth_icc=icc))
        res.append({"name": name, "env": env, "icc": icc, "C": int(Y.shape[0]), "real": real, "normal": syn}); log(f"  {name:45s} C={Y.shape[0]} icc={icc:.3f}  done at {time.time() - T0:.0f}s")
    env = [r["env"] for r in res]; envs = sorted(set(env)); SUM = {}
    V = lambda kind, key, a, f: np.array([r[kind]["cells"][key][a][f] for r in res])

    def envcount(d):
        return int(sum(np.mean(d[[i for i, e in enumerate(env) if e == u]]) < 0 for u in envs))

    # ---------------------------------------------------------------- 0. validation against Table 4
    T4 = {"k4_n3": (0.23, 0.80, 0.64, 0.57, 0.28, 0.64, 0.61, 0.46), "k4_n5": (0.16, 0.63, 0.56, 0.46, 0.18, 0.50, 0.48, 0.37), "k8_n3": (0.39, 0.88, 0.74, 0.61, 0.39, 0.69, 0.61, 0.48),
          "k8_n5": (0.27, 0.67, 0.60, 0.48, 0.24, 0.52, 0.48, 0.38), "k16_n3": (0.55, 1.02, 0.86, 0.70, 0.48, 0.74, 0.61, 0.49), "k16_n5": (0.34, 0.81, 0.67, 0.55, 0.30, 0.55, 0.48, 0.39)}
    ref6 = {r["name"]: r for r in json.load(open("pilots/out/rev6_reporting.json"))["per_landscape"]}
    log("\n## 0. Validation: this harness (explicit searches) against Table 4 of an early draft of the paper (rev6_reporting.py, draw of k integrated out). Medians over 19 landscapes, pooled seed SDs: this run / Table 4.\n")
    rows = []
    for k in MAIN_KS:
        for n in NS:
            key = f"k{k}_n{n}"; t = T4[key]; mine = []
            for kind in ("real", "normal"): mine += [np.median(V(kind, key, "naive", "bias")), np.median(V(kind, key, "naive", "rmse")), np.median(V(kind, key, "fresh_m1", "rmse")), np.median(V(kind, key, "pool_m1", "rmse"))]
            wins = int((V("real", key, "fresh_m1", "d_naive") < 0).sum()); winsn = int((V("normal", key, "fresh_m1", "d_naive") < 0).sum())
            # per landscape against rev6_reporting.json: largest |difference| in units of the combined Monte Carlo s.e.
            zmax = 0.0; dmax = 0.0
            for r in res:
                c6c = ref6[r["name"]]["real"]["cells"][key]; sd6 = ref6[r["name"]]["real"]["pooled_sd"]
                for a, b in (("naive", "naive"), ("fresh_m1", f"fresh{n}"), ("pool_m1", f"pool{n}")):
                    d = r["real"]["cells"][key][a]["rmse"] - c6c[f"rmse_{b}_raw"] / sd6; s = math.hypot(r["real"]["cells"][key][a]["rmse_se"], c6c[f"rmse_{b}_raw_se"] / sd6)
                    dmax = max(dmax, abs(d)); zmax = max(zmax, abs(d) / s if s > 0 else 0.0)
            SUM[f"validation|{key}"] = {"mine": [float(x) for x in mine], "table4": list(t), "fresh_below_naive_real": wins, "fresh_below_naive_normal": winsn, "max_abs_diff_per_landscape": dmax, "max_z_per_landscape": zmax}
            rows.append([f"best of {k}", n] + [f"{a:+.3f} / {b:+.2f}" if i % 4 == 0 else f"{a:.3f} / {b:.2f}" for i, (a, b) in enumerate(zip(mine, t))] + [f"{wins} / 16", f"{winsn} / 19", f"{dmax:.3f} ({zmax:.1f} s.e.)"])
    c6.md(log, ["Search", "Seeds", "RL-2 naive bias", "RL-2 naive", "RL-2 fresh", "RL-2 pooled", "Normal naive bias", "Normal naive", "Normal fresh", "Normal pooled", "RL-2 landscapes fresh < naive (mine / Table 4)", "Normal (mine / Table 4)",
                "largest per-landscape |RMSE difference| to rev6_reporting.json (naive, fresh, pooled)"], rows)
    # ---------------------------------------------------------------- 1. main table
    for kind, ttl in (("real", "RL-2"), ("normal", "normal twins")):
        log(f"\n## 1. {ttl}: bias / RMSE in pooled seed SDs, medians over 19 landscapes. In brackets: landscapes of 19 with RMSE below the naive score's / below the fresh-seed mean's at m = n.\n")
        for grp, names in (("search alone", ("naive",) + ALONE), ("two stages, m = n", tuple(f"{e}_m1" for e in TWO)), ("two stages, m = 2n", tuple(f"{e}_m2" for e in TWO))):
            rows = []
            for k in KS:
                for n in NS:
                    key = f"k{k}_n{n}"; row = [f"best of {k}" + ("" if k in MAIN_KS else " (suppl.)"), n]
                    for a in names:
                        b = np.median(V(kind, key, a, "bias")); r_ = np.median(V(kind, key, a, "rmse")); s = f"{b:+.3f} / {r_:.3f}"
                        if a != "naive": s += f" ({int((V(kind, key, a, 'd_naive') < 0).sum())}" + (f" / {int((V(kind, key, a, 'd_fresh') < 0).sum())})" if a != "fresh_m1" else ")")
                        SUM[f"{kind}|{key}|{a}"] = {"median_bias": float(b), "median_rmse": float(r_)}
                        row.append(s)
                    rows.append(row)
            log(f"{grp}:"); c6.md(log, ["Search", "Seeds"] + list(names), rows); log("")
    # ---------------------------------------------------------------- 2. differences with intervals, counts by environment
    log("\n## 2. RL-2: RMSE minus the naive score's and minus the fresh-seed mean's (m = n), pooled seed SDs: median over landscapes [95% interval, environments resampled]; landscapes of 19 lower (of which within 2 Monte Carlo s.e. of zero, either sign, in round brackets); environments of 10 with a negative mean difference.\n")
    for ref, tag, refname in (("naive", "d_naive", "naive"), ("fresh_m1", "d_fresh", "fresh (m = n)"), (None, "d_pool", "pooled (same m)")):
        names = [a for a in ESTS if a != "naive" and a != ref and (tag != "d_pool" or (a[-3:] in ("_m1", "_m2") and not a.startswith("pool")))]
        rows = []
        for k in KS:
            for n in NS:
                key = f"k{k}_n{n}"; row = [f"best of {k}" + ("" if k in MAIN_KS else " (suppl.)"), n]
                for a in names:
                    d = V("real", key, a, tag); s = V("real", key, a, tag + "_se"); ci = c6.cboot(d, env); cim = c6.cboot(d, env, stat=np.nanmean); nl = int((d < 0).sum()); und = int((np.abs(d) < 2 * s).sum()); ne = envcount(d)
                    SUM[f"real|{key}|{a}|{tag}"] = {"median_ci": ci, "mean_ci": cim, "landscapes_lower": nl, "within_2se": und, "envs_lower": ne, "max_mcse": float(s.max()), "median_mcse": float(np.median(s))}
                    row.append(f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]; {nl} ({und}); {ne}")
                rows.append(row)
        log(f"against {refname}:"); c6.md(log, ["Search", "Seeds"] + names, rows); log("")
    # ---------------------------------------------------------------- 3. Monte Carlo error
    mc = {a: [r["real"]["cells"][f"k{k}_n{n}"][a]["rmse_se"] for r in res for k in MAIN_KS for n in NS] for a in ESTS}
    mcd = [r["real"]["cells"][f"k{k}_n{n}"][a]["d_naive_se"] for r in res for k in MAIN_KS for n in NS for a in ESTS if a != "naive"]
    mcb = [r["real"]["cells"][f"k{k}_n{n}"][a]["bias_se"] for r in res for k in MAIN_KS for n in NS for a in ESTS]
    log(f"\n## 3. Monte Carlo standard errors of one landscape's value ({N_BLK} blocks of {R_BLK}; six main cells; pooled seed SDs): RMSE median {np.median(sum(mc.values(), [])):.4f}, max {np.max(sum(mc.values(), [])):.4f}; "
        f"bias median {np.median(mcb):.4f}, max {np.max(mcb):.4f}; paired RMSE difference to naive median {np.median(mcd):.4f}, max {np.max(mcd):.4f}.")
    SUM["mcse"] = {"rmse_median": float(np.median(sum(mc.values(), []))), "rmse_max": float(np.max(sum(mc.values(), []))), "bias_median": float(np.median(mcb)), "bias_max": float(np.max(mcb)), "d_naive_median": float(np.median(mcd)), "d_naive_max": float(np.max(mcd))}
    # ---------------------------------------------------------------- 4. claims
    log("\n## 4. Claim checks\n")
    log("(a) 'Shrinkage over-corrected on both Acrobot landscapes of RL-2'. Acrobot landscapes: bias of naive / shrink (Monte Carlo s.e.), RMSE shrink over RMSE naive; same for shrink_fresh at m = n against pooled.\n")
    acro = [r for r in res if "acrobot" in r["name"]]; rows = []
    for r in acro:
        for k in KS:
            for n in NS:
                c = r["real"]["cells"][f"k{k}_n{n}"]
                rows.append([r["name"], f"best of {k}", n, f"{c['naive']['bias']:+.3f} ({c['naive']['bias_se']:.3f})", f"{c['shrink']['bias']:+.3f} ({c['shrink']['bias_se']:.3f})", f"{c['shrink']['rmse'] / c['naive']['rmse']:.2f}",
                             f"{c['shrink_top']['bias']:+.3f}", f"{c['formula']['bias']:+.3f}", f"{c['pool_m1']['bias']:+.3f}", f"{c['shrink_fresh_m1']['bias']:+.3f} ({c['shrink_fresh_m1']['bias_se']:.3f})", f"{c['shrink_fresh_m1']['rmse'] / c['pool_m1']['rmse']:.2f}"])
    c6.md(log, ["Landscape", "Search", "Seeds", "naive bias", "shrink bias", "RMSE shrink / naive", "shrink_top bias", "formula bias", "pooled bias (m = n)", "shrink + fresh bias (m = n)", "RMSE shrink + fresh / pooled"], rows)
    SUM["acrobot"] = {r["name"]: {key: {a: r["real"]["cells"][key][a] for a in ("naive", "shrink", "shrink_top", "formula", "pool_m1", "shrink_fresh_m1")} for key in r["real"]["cells"]} for r in acro}
    log("\n(b) Shrinkage bias by landscape, range over the 19 landscapes (pooled seed SDs), and the count of landscapes with a negative shrink bias beyond 2 Monte Carlo s.e.:")
    for k in KS:
        for n in NS:
            key = f"k{k}_n{n}"; b = V("real", key, "shrink", "bias"); s = V("real", key, "shrink", "bias_se"); bn = V("real", key, "naive", "bias")
            log(f"   best of {k:2d} on {n}: naive median {np.median(bn):+.3f}; shrink median {np.median(b):+.3f}, range {b.min():+.3f} ({res[int(b.argmin())]['name']}) to {b.max():+.3f} ({res[int(b.argmax())]['name']}); negative beyond 2 s.e. in {int((b < -2 * s).sum())} of 19, positive beyond 2 s.e. in {int((b > 2 * s).sum())}")
            SUM[f"shrink_bias_range|{key}"] = {"median": float(np.median(b)), "min": float(b.min()), "argmin": res[int(b.argmin())]["name"], "max": float(b.max()), "argmax": res[int(b.argmax())]["name"], "neg_2se": int((b < -2 * s).sum()), "pos_2se": int((b > 2 * s).sum())}
    log("\n(c) 'Did not reliably lower error for searches of 4 or 8 configurations': see section 2, columns shrink, shrink_top and formula against naive. Sign-test p-values (two-sided, landscapes taken as independent) for shrink against naive: "
        + "; ".join(f"best of {k} on {n}: {int((V('real', f'k{k}_n{n}', 'shrink', 'd_naive') < 0).sum())} of 19, p = {c6.signtest(int((V('real', f'k{k}_n{n}', 'shrink', 'd_naive') < 0).sum()), 19):.3f}" for k in KS for n in NS))
    log("\n(d) boot_max against its stated target, the best true mean among the k searched: bias / RMSE, medians over landscapes (naive against the same target in brackets):")
    for k in KS:
        for n in NS:
            key = f"k{k}_n{n}"; log(f"   best of {k:2d} on {n}: {np.median(V('real', key, 'boot_max@best', 'bias')):+.3f} / {np.median(V('real', key, 'boot_max@best', 'rmse')):.3f}  ({np.median(V('real', key, 'naive@best', 'bias')):+.3f} / {np.median(V('real', key, 'naive@best', 'rmse')):.3f})")
    log("\n(e) Relative error of shrink against naive by landscape reliability (Appendix D.2: 'rises with the landscape's reliability'): Spearman correlation across 19 landscapes of RMSE shrink / RMSE naive with the reliability: "
        + "; ".join(f"best of {k} on {n}: {stats.spearmanr([r['icc'] for r in res], V('real', f'k{k}_n{n}', 'shrink', 'rmse') / V('real', f'k{k}_n{n}', 'naive', 'rmse'))[0]:+.2f}" for k in KS for n in NS))
    json.dump(c6.jsonable({"settings": {"N_BLK": N_BLK, "R_BLK": R_BLK, "KS": KS, "MAIN_KS": MAIN_KS, "NS": NS, "NPOOL": NPOOL, "truth_seeds": 30, "NB": NB, "tie_rel": c6.TIE_REL, "emax": EK, "unit": "pooled seed SD of the landscape (all configurations, all 50 seeds)"},
                           "per_landscape": res, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
