"""The Risk-Aware ARLBench (RL-2) columns of Tables 2 and 3 (inflation in pooled seed SDs and in own standard errors) at high precision.

Run:  python -I -B pilots/rev13_precise.py            -> pilots/out/rev13_precise.{json,log}

Why: earlier these columns came from rev7_inflation.py (30,000 random selection subsets, formula from 300 random
halvings) and rev6_units.py (6,000 random seed splits). Reruns with other seeds moved the last printed digit of several
entries; the median in own standard errors at best of 16 on three seeds was 1.0137, 1.017 or 1.0158 depending on the run. This
script measures the same quantities with R = 300,000 selection subsets per landscape and number of seeds, and the
formula from H = 20,000 random halvings. ARLBench (RL-1) is enumerated in rev7_inflation.py and rev6_units.py and
needs no such run.

Per landscape and search size (best of k in 4, 8, 16, 64 on n in 1, 3, 5 seeds):
  measured   E[d] / pooled seed SD, d = the winner's mean on its n selection seeds minus its mean on all other seeds
             (the identity design of rev7_inflation.py; the expectation does not depend on how many of the other
             seeds form the held-out mean, so it also equals the design of rev6_units.py);
  own_se     E[d] / E[se], se = SD of the winner's n selection-seed returns / sqrt(n)  (n >= 3);
  zero_share share of searches with se = 0 (a zero-error-bar landscape has more than 5%);
  formula    mean over H random halves A of the seeds of e_k (MSW / n) / sqrt(tau^2 + MSW / n), one-way ANOVA of A.
Search: shared seed indices, ties at random after rounding to 1e-9 of the landscape's range, the draw of k integrated
out (rev6_common.rank_weights, tie_order). Summaries over the 19 landscapes as in rev7_inflation.py and
rev11_landscapes.py: medians with environment-resampling ranges (rev7_common.med_ci), quartiles, the ratio of
medians, the median of the landscapes' own ratios, the median relative error of the formula, counts within 20% and
within a factor of two, medians without zero-error-bar landscapes and without the landscapes that have more than half
of their final returns at the minimum.
Monte Carlo error: per landscape from 20 batches; that of a median from the replicate runs (pilots/rev13_seedrun.py).
Top-up: at best of 16 on three seeds the median of Table 4 is 1.015 to within a few units of the fourth decimal, on
the rounding boundary of the second, and at best of 8 on five seeds it is 0.5855, just above another. The median
landscape at each of these two search sizes is therefore measured once more with R_TOP = 4,000,000 further subsets.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, math, sys
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6
import rev7_common as c7

OUT = "pilots/out/rev13_precise"; R = 300000; H = 20000; NB = 20; CHUNK = 2000; FLAG = 0.05; R_TOP = 4000000; TOPUP = [(16, 3), (8, 5)]
KS = (4, 8, 16, 64); NS = (1, 3, 5); SIX = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]; ROWS = SIX + [(16, 1), (64, 3)]
if len(sys.argv) > 2 and sys.argv[1] == "--smoke": R, H, R_TOP, OUT = 4000, 400, 40000, sys.argv[2]          # quick check of the code path; not a reported run


def topup(li, Y, k, n):
    """E[d] / E[se] of one landscape at best of k on n seeds from R_TOP further random selection subsets."""
    rng = np.random.default_rng([1321, li, k, n]); C, S = Y.shape; tol = c6.TIE_REL * np.ptp(Y); tot = Y.sum(1); w = c6.rank_weights(C, k); D = []; E = []
    for c0 in range(0, R_TOP, CHUNK):
        sel = np.argsort(rng.random((CHUNK, S)), 1)[:, :n]; Ys = Y[:, sel]; sx = Ys.sum(2); X = (sx / n).T; T = ((tot[:, None] - sx) / (S - n)).T
        o = c6.tie_order(X, rng, tol); D.append(np.take_along_axis(X - T, o, 1) @ w); E.append(np.take_along_axis((Ys.std(2, ddof=1) / math.sqrt(n)).T, o, 1) @ w)
    d = np.concatenate(D); e = np.concatenate(E); bd = np.array([x.mean() for x in np.array_split(d, NB)]); be = np.array([x.mean() for x in np.array_split(e, NB)])
    return {"subsets": R_TOP, "own_se": float(d.mean() / e.mean()), "own_se_mcse": float((bd / be).std(ddof=1) / math.sqrt(NB))}


def one(li, name, env, Y):
    rng = np.random.default_rng([1320, li]); C, S = Y.shape; tol = c6.TIE_REL * np.ptp(Y); tot = Y.sum(1); sd = math.sqrt(Y.var(1, ddof=1).mean())
    W = {k: c6.rank_weights(C, k) for k in KS}; res = {"name": name, "env": env, "C": C, "S": S, "pooled_sd": sd, "share_at_minimum": float((Y == Y.min()).mean()), "cells": {}}
    for n in NS:
        acc = {k: {"d": [], "se": [], "zero": []} for k in W}
        for c0 in range(0, R, CHUNK):
            sel = np.argsort(rng.random((CHUNK, S)), 1)[:, :n]; Ys = Y[:, sel]; sx = Ys.sum(2); X = (sx / n).T; T = ((tot[:, None] - sx) / (S - n)).T
            o = c6.tie_order(X, rng, tol); d = np.take_along_axis(X - T, o, 1)
            if n > 1: s = np.take_along_axis((Ys.std(2, ddof=1) / math.sqrt(n)).T, o, 1)
            for k in W:
                acc[k]["d"].append(d @ W[k])
                if n > 1: acc[k]["se"].append(s @ W[k]); acc[k]["zero"].append((s <= tol).astype(float) @ W[k])
        for k in W:
            d = np.concatenate(acc[k]["d"]); bd = np.array([x.mean() for x in np.array_split(d, NB)])
            c = {"d_raw": float(d.mean()), "measured": float(d.mean() / sd), "measured_mcse": float(bd.std(ddof=1) / math.sqrt(NB) / sd)}
            if n > 1:
                s = np.concatenate(acc[k]["se"]); bs = np.array([x.mean() for x in np.array_split(s, NB)]); c["se_raw"] = float(s.mean()); c["zero_share"] = float(np.concatenate(acc[k]["zero"]).mean())
                c["own_se"] = float(d.mean() / s.mean()) if s.mean() > 0 else float("inf"); c["own_se_mcse"] = float((bd / bs).std(ddof=1) / math.sqrt(NB)) if s.mean() > 0 else float("nan")
            res["cells"][f"k{k}_n{n}"] = c
    F = {key: [] for key in res["cells"]}
    for _ in range(H):
        an = c6.anova1(Y[:, rng.permutation(S)[: S // 2]])
        for k in KS:
            for n in NS:
                den = math.sqrt(an["sb2"] + an["sw2"] / n); F[f"k{k}_n{n}"].append(c7.ek(k) * (an["sw2"] / n) / den if den > 0 else float("nan"))
    for key, v in F.items(): v = np.array(v); res["cells"][key]["formula"] = float(np.nanmean(v) / sd); res["cells"][key]["formula_mcse"] = float(np.nanstd(v, ddof=1) / math.sqrt(len(v)) / sd)
    print(name, f"{c6.time.time() - c6.T0:.0f}s", flush=True)
    return res


def main():
    log = c6.Log(OUT + ".log"); log(f"rev13_precise.py  numpy {np.__version__}; RL-2, {R} random selection subsets per landscape and n, formula from {H} random halvings; ties at random, seeded")
    DATA = c6.load("RL-2"); L = [one(li, name, env, Y) for li, (name, env, Y) in enumerate(DATA)]; env = [r["env"] for r in L]; SUM = {}
    atmin = np.array([r["share_at_minimum"] > 0.5 for r in L]); g = lambda key, a: np.array([r["cells"][key].get(a, np.nan) for r in L], float)
    log(f"\n{len(L)} landscapes; more than half of the final returns at the minimum: {int(atmin.sum())} ({', '.join(r['name'] for r, a in zip(L, atmin) if a)})")
    log("\n## Table 3, Risk-Aware ARLBench columns: measured median [environment-resampling range]; formula median; ratio of medians; median of the landscapes' ratios; median relative error; within 20%; within a factor of two; measured median without the landscapes at their minimum\n"); rows = []
    for k, n in ROWS:
        key = f"k{k}_n{n}"; y = g(key, "measured"); x = g(key, "formula"); ci = c7.med_ci(y, env); rel = np.abs(x - y) / y; rat = x / y
        SUM[key] = {"measured_median": ci, "formula_median": float(np.median(x)), "ratio_of_medians": float(np.median(x) / np.median(y)), "median_of_ratios": float(np.median(rat)), "median_relative_error": float(np.median(rel)),
                    "within20": int((rel <= 0.2).sum()), "within_factor_two": int(((rat >= 0.5) & (rat <= 2)).sum()), "measured_median_without_at_minimum": float(np.median(y[~atmin])),
                    "max_measured_mcse": float(g(key, "measured_mcse").max()), "max_formula_mcse": float(g(key, "formula_mcse").max())}
        rows.append([f"best of {k}", n, c6.fci(ci, "%.4f"), f"{np.median(x):.4f}", f"{np.median(x) / np.median(y):.3f}", f"{np.median(rat):.3f}", f"{np.median(rel) * 100:.1f}%", f"{int((rel <= 0.2).sum())}", f"{int(((rat >= 0.5) & (rat <= 2)).sum())}", f"{np.median(y[~atmin]):.4f}"])
    c6.md(log, ["Search", "Seeds", "measured", "formula", "ratio of medians", "median of ratios", "median relative error", "within 20%", "within a factor of two", "measured, without landscapes at their minimum"], rows)
    log("\n## Table 4, Risk-Aware ARLBench columns: inflation in the winner's own standard error: median (quartiles); zero-error-bar landscapes; median without them; median without the landscapes at their minimum; median landscape (its Monte Carlo s.e.)\n"); rows = []
    for k, n in SIX:
        key = f"k{k}_n{n}"; x = g(key, "own_se"); z = g(key, "zero_share"); q1, med, q3 = (float(v) for v in np.percentile(x, [25, 50, 75])); fl = z > FLAG; mid = L[np.argsort(x)[len(x) // 2]]
        SUM[key].update({"own_se_median": med, "own_se_q1": q1, "own_se_q3": q3, "zero_error_bar_landscapes": int(fl.sum()), "own_se_median_without_zero_error_bar": float(np.median(x[~fl])),
                         "own_se_median_without_at_minimum": float(np.median(x[~atmin])), "max_zero_share": float(z.max()), "median_landscape": mid["name"], "median_landscape_mcse": mid["cells"][key]["own_se_mcse"]})
        rows.append([f"best of {k}", n, f"{med:.4f} ({q1:.4f} to {q3:.4f})", f"{int(fl.sum())} of {len(L)}", f"{np.median(x[~fl]):.4f}", f"{np.median(x[~atmin]):.4f}", f"{mid['name']} ({mid['cells'][key]['own_se_mcse']:.4f})"])
    c6.md(log, ["Search", "Seeds", "own standard error: median (quartiles)", "zero-error-bar landscapes", "median without them", "median without landscapes at their minimum", "median landscape (Monte Carlo s.e.)"], rows)
    for k, n in TOPUP:
        key = f"k{k}_n{n}"; li = int(np.argsort(g(key, "own_se"))[len(L) // 2]); t = topup(li, DATA[li][2], k, n); m = L[li]["cells"][key]
        w1, w2 = R, R_TOP; t["landscape"] = L[li]["name"]; t["own_se_main_pass"] = m["own_se"]; t["own_se_pooled"] = (w1 * m["own_se"] + w2 * t["own_se"]) / (w1 + w2)
        t["own_se_pooled_mcse"] = math.sqrt((w1 * m["own_se_mcse"]) ** 2 + (w2 * t["own_se_mcse"]) ** 2) / (w1 + w2); SUM[key]["topup_of_median_landscape"] = t
        log(f"\nTop-up at best of {k} on {n}: median landscape {t['landscape']}; main pass {m['own_se']:.5f} ({m['own_se_mcse']:.5f}); {R_TOP} further subsets {t['own_se']:.5f} ({t['own_se_mcse']:.5f}); pooled {t['own_se_pooled']:.5f} ({t['own_se_pooled_mcse']:.5f})")
    for r in L: r["zero_error_bar_sizes"] = int(sum(r["cells"][f"k{k}_n{n}"]["zero_share"] > FLAG for k, n in SIX))
    log("\nSearch sizes (of six) with a zero error bar, per landscape: " + ", ".join(f"{r['name']} {r['zero_error_bar_sizes']}" for r in L))
    f2 = float(np.mean([(lambda rat: (rat >= 0.5) & (rat <= 2))(r["cells"][f"k{k}_n{n}"]["formula"] / r["cells"][f"k{k}_n{n}"]["measured"]) for r in L for k, n in SIX])); SUM["six"] = {"share_within_factor_two": f2}
    log(f"\nCombinations of landscape and search size (six sizes) with the formula within a factor of two: {f2 * 100:.1f}%")
    json.dump(c6.jsonable({"settings": {"R": R, "halvings": H, "batches": NB, "flag_share": FLAG, "R_TOP": R_TOP}, "per_landscape": L, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
