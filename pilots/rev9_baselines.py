"""Baselines and small recomputations. Saved outputs and closed-form
normal theory only; no landscape is loaded.

A. Coverage of a nominal 95% t-interval on m seeds against a 30-seed truth.
   Normal baseline, exact: (xbar_m - xbar_T) / (s / sqrt(m)) = sqrt(1 + m / T) * t_{m-1}, so the coverage is
   P(|t_{m-1}| < t_{0.975, m-1} / sqrt(1 + m / T)), T = 30. Measured: the median over the 19 RL-2 landscapes of the
   coverage on m fresh (unused) seeds of the winner, per search cell, from pilots/out/rev6_reporting.json
   (c_fresh<m>; c_unsel is the same thing at m = n). Shortfall = baseline - measured, at every m.
B. The two rates under Table 2 without any selection, under normality, for the layouts of rev6_units.py (the truth is
   the mean of T held-out seeds: T = 5 on RL-1, T = 25 on RL-2; T = infinity for reference):
     P(mean of n seeds - truth > one own standard error)      = P(t_{n-1} >  1 / sqrt(1 + n / T))
     P(truth below the lower limit of the own 95% t-interval) = P(t_{n-1} >  t_{0.975, n-1} / sqrt(1 + n / T))
   and by symmetry the same for the opposite tails. Measured beside them: the medians over landscapes of both tails
   from pilots/out/rev6_units.json.
C. Fresh against pooled under the normal model. With Q = R_n + (1 - R_n) E[Zmax_k^2] (the search-time score's mean
   squared error in units of s^2 / n; Zmax_k = largest of k standard normals), the mean squared errors are
   search-time Q s^2 / n, fresh s^2 / m, pooled (n Q + m) s^2 / (n + m)^2. Hence
     fresh beats search-time at m = n      iff Q > 1          (true for k >= 3)
     pooled beats search-time              iff Q > n / (2 n + m)   (always, since Q >= 1 for k >= 2)
     pooled beats fresh                    iff Q <= 2 + n / m.
   Printed: E[Zmax_k], E[Zmax_k^2], and for each (k, n, m) the single-run reliability r below which pooling loses to
   fresh seeds. Then the counts in pilots/out/rev6_reporting.json for RL-2 and for its normal twins, and the landscapes
   in which pooling loses, with their reliability and the model's verdict at that reliability.
D. Fresh seeds at m = n + 2 against the search-time score (m = 5 after n = 3, m = 7 after n = 5), landscapes of 19.
E. RL-3, main variant: inflation in own standard errors over the six small-search cells for all 38 landscapes and for
   the landscapes with less than a quarter of their final returns imputed (pilots/out/rev7_rl3_cache.log,
   "failed-at-end"), from pilots/out/rev7_inflation_rl3.json (ratio of means E[d] / E[own s.e.] per landscape).
F. Seeds per configuration at 15 runs under the normal model, at every landscape's own single-run reliability
   (pilots/out/rev7_inflation_rl12.json, 'icc'): expected percentile rank of the winner of best of 15 // n on n seeds
   minus that of best of 15 on one seed, and the part that is order statistics, k / (k + 1). Simulated with common
   random numbers (seed 9, 400,000 searches). Compared with Table 7 of the paper (pilots/out/rev7_seedcost.log).

Run from the project root:  python -I pilots/rev9_baselines.py
Writes pilots/out/rev9_baselines.json and pilots/out/rev9_baselines.log. CPU only, well under a minute.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, math, re, sys
import numpy as np
from scipy import integrate, optimize, stats
sys.dont_write_bytecode = True

OUT = "pilots/out/rev9_baselines"
CELLS = [(k, n) for k in (4, 8, 16) for n in (3, 5)]
_lines = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s); _lines.append(s)


def cover_normal(m, T=30.0):
    return float(1 - 2 * stats.t.sf(stats.t.ppf(0.975, m - 1) / math.sqrt(1 + m / T), m - 1))


def zmax_moments(k):
    f = lambda z, p: z ** p * k * stats.norm.pdf(z) * stats.norm.cdf(z) ** (k - 1)
    return integrate.quad(f, -12, 12, args=(1,))[0], integrate.quad(f, -12, 12, args=(2,))[0]


def main():
    res = {}

    # ---------------------------------------------------------------- A
    rep = json.load(open("pilots/out/rev6_reporting.json")); L = rep["per_landscape"]; MS = (3, 5, 7, 10, 11, 15)
    base = {m: cover_normal(m) for m in MS}
    log("## A. Coverage of the nominal 95% t-interval on m fresh seeds against the 30-seed truth: normal baseline (exact), RL-2 median over 19 landscapes, shortfall in points")
    log("normal baseline, exact: " + ", ".join(f"m = {m}: {base[m]:.4f}" for m in MS) + f"; against an exact truth: 0.9500")
    log("| Search | Seeds n | " + " | ".join(f"m = {m}: RL-2 / normal / shortfall" for m in MS) + " |"); log("|---|---|" + "---|" * len(MS))
    A = {"normal_baseline": {str(m): base[m] for m in MS}, "cells": {}}
    for k, n in CELLS:
        row = {}
        for m in MS:
            med = float(np.median([p["real"]["cells"][f"k{k}_n{n}"][f"c_fresh{m}"] for p in L])); row[str(m)] = {"rl2_median": med, "shortfall_points": 100 * (base[m] - med)}
        row["unselected_m_equals_n"] = float(np.median([p["real"]["cells"][f"k{k}_n{n}"]["c_unsel"] for p in L]))
        A["cells"][f"k{k}_n{n}"] = row
        log(f"| best of {k} | {n} | " + " | ".join(f"{row[str(m)]['rl2_median']:.3f} / {base[m]:.3f} / {row[str(m)]['shortfall_points']:.1f}" for m in MS) + " |")
    for m in MS:
        v = [A["cells"][f"k{k}_n{n}"][str(m)] for k, n in CELLS]
        A[f"range_m{m}"] = {"rl2_median": [min(x["rl2_median"] for x in v), max(x["rl2_median"] for x in v)], "shortfall_points": [min(x["shortfall_points"] for x in v), max(x["shortfall_points"] for x in v)]}
        log(f"   m = {m}: RL-2 median coverage over the six cells {A[f'range_m{m}']['rl2_median'][0]:.3f} to {A[f'range_m{m}']['rl2_median'][1]:.3f}; normal baseline {base[m]:.3f}; shortfall {A[f'range_m{m}']['shortfall_points'][0]:.1f} to {A[f'range_m{m}']['shortfall_points'][1]:.1f} points")
    un = {n: [A["cells"][f"k{k}_n{n}"]["unselected_m_equals_n"] for k in (4, 8, 16)] for n in (3, 5)}
    for n in (3, 5):
        log(f"   'without selection' column of Table 5, n = {n}: {min(un[n]):.3f} to {max(un[n]):.3f}; baseline {base[n]:.3f}; shortfall {100 * (base[n] - max(un[n])):.1f} to {100 * (base[n] - min(un[n])):.1f} points")
    A["table5_without_selection_shortfall_points"] = [min(100 * (base[n] - max(un[n])) for n in (3, 5)), max(100 * (base[n] - min(un[n])) for n in (3, 5))]
    log(f"   Table 5, all six cells: shortfall against the normal baseline {A['table5_without_selection_shortfall_points'][0]:.1f} to {A['table5_without_selection_shortfall_points'][1]:.1f} points")
    res["A_coverage"] = A

    # ---------------------------------------------------------------- B
    log("\n## B. No-selection baselines for the two rates under Table 2 (normal data; truth = mean of T held-out seeds)")
    B = {"normal": {}, "measured": {}}
    log("| Seeds n | Truth seeds T | P(score more than one own s.e. above the truth) = P(more than one below) | P(truth below the own 95% interval) = P(truth above it) |"); log("|---|---|---|---|")
    for n in (3, 5):
        for T, lab in ((5, "5 (RL-1 layout)"), (25, "25 (RL-2 layout)"), (float("inf"), "exact truth")):
            f = math.sqrt(1 + (n / T if math.isfinite(T) else 0.0)); a = float(stats.t.sf(1 / f, n - 1)); b = float(stats.t.sf(stats.t.ppf(0.975, n - 1) / f, n - 1))
            B["normal"][f"n{n}_T{T}"] = {"above_one_se": a, "below_interval": b}; log(f"| {n} | {lab} | {a:.3f} | {b:.4f} |")
    vals = [v for kk, v in B["normal"].items() if "inf" not in kk]
    B["normal_range_layouts"] = {"above_one_se": [min(v["above_one_se"] for v in vals), max(v["above_one_se"] for v in vals)], "below_interval": [min(v["below_interval"] for v in vals), max(v["below_interval"] for v in vals)]}
    log(f"   over the two layouts and n = 3, 5: one-s.e. rate {B['normal_range_layouts']['above_one_se'][0]:.3f} to {B['normal_range_layouts']['above_one_se'][1]:.3f}; one-sided interval miss {B['normal_range_layouts']['below_interval'][0]:.4f} to {B['normal_range_layouts']['below_interval'][1]:.4f}")
    U = json.load(open("pilots/out/rev6_units.json"))["per_landscape"]
    log("measured, medians over landscapes (rev6_units.json): score > 1 own s.e. above / below the truth; truth below / above the own 95% interval; normal no-selection baseline for that layout in brackets")
    allv = {a: [] for a in ("above1", "below1", "tbelow", "tabove")}
    for coll, T in (("RL-1", 5), ("RL-2", 25)):
        for k, n in CELLS:
            g = lambda a: float(np.median([p["cells"][f"k{k}_n{n}"][a] for p in U[coll]]))
            m = {"above1": g("ii_share_above_1"), "below1": g("ii_share_below_m1"), "tbelow": g("ii_share_above_tcrit"), "tabove": g("ii_share_below_mtcrit")}
            B["measured"][f"{coll}|k{k}_n{n}"] = m; nb = B["normal"][f"n{n}_T{T}"]
            for a in allv: allv[a].append(m[a])
            log(f"   {coll} best of {k:2d} on {n}: above {100 * m['above1']:.1f}%, below {100 * m['below1']:.1f}% [{100 * nb['above_one_se']:.1f}% each]; truth below interval {100 * m['tbelow']:.1f}%, above {100 * m['tabove']:.1f}% [{100 * nb['below_interval']:.1f}% each]")
    B["measured_range"] = {a: [min(v), max(v)] for a, v in allv.items()}
    log("   ranges over both collections and the six cells: " + "; ".join(f"{a} {100 * v[0]:.1f}% to {100 * v[1]:.1f}%" for a, v in B["measured_range"].items()))
    res["B_no_selection"] = B

    # ---------------------------------------------------------------- C
    log("\n## C. Fresh against pooled under the normal model")
    C = {"zmax": {}, "threshold_r": {}}
    for k in (2, 3, 4, 8, 16, 64):
        e1, e2 = zmax_moments(k); C["zmax"][str(k)] = {"e_k": e1, "E_Zmax_squared": e2}; log(f"   k = {k:2d}: e_k = E[Zmax] = {e1:.4f}; E[Zmax^2] = {e2:.4f}")
    log("pooled beats fresh iff R_n + (1 - R_n) E[Zmax^2] <= 2 + n / m. Single-run reliability r below which pooling LOSES to fresh seeds ('never' = pooling wins at every r):")
    log("| Search | Seeds n | " + " | ".join(f"m = {m}" for m in (3, 5, 10, 15)) + " |"); log("|---|---|---|---|---|---|")

    def r_thresh(k, n, m):
        e2 = C["zmax"][str(k)]["E_Zmax_squared"]; lim = 2 + n / m
        if e2 <= lim: return None                               # even at R_n = 0 pooling wins
        Rn = (e2 - lim) / (e2 - 1); return Rn / (n - (n - 1) * Rn)   # invert R_n = n r / (1 + (n - 1) r)
    for k, n in CELLS:
        row = []
        for m in (3, 5, 10, 15):
            t = r_thresh(k, n, m); C["threshold_r"][f"k{k}_n{n}_m{m}"] = t; row.append("never" if t is None else f"{t:.3f}")
        log(f"| best of {k} | {n} | " + " | ".join(row) + " |")

    def wins(src, a, b, cell):   # landscapes where report a has lower RMSE than report b
        return [p["name"] for p in L if p[src]["cells"][cell][f"rmse_{a}_raw"] < p[src]["cells"][cell][f"rmse_{b}_raw"]]
    counts = {}; log("pooled beats fresh, landscapes of 19: RL-2 / normal twins; then the landscapes where pooling loses (reliability; model verdict at that reliability)")
    icc = {p["name"]: p["icc"] for p in L}
    for k, n in CELLS:
        for m in (3, 5, 10, 15):
            cell = f"k{k}_n{n}"; wr = wins("real", f"pool{m}", f"fresh{m}", cell); wn = wins("normal", f"pool{m}", f"fresh{m}", cell)
            lose_r = [x for x in icc if x not in wr]; lose_n = [x for x in icc if x not in wn]; t = r_thresh(k, n, m)
            pred = [x for x in icc if t is not None and icc[x] < t]
            counts[f"{cell}_m{m}"] = {"rl2": len(wr), "normal_twins": len(wn), "rl2_losers": lose_r, "normal_losers": lose_n, "model_predicts_loss": pred,
                                      "pooled_beats_naive_rl2": len(wins("real", f"pool{m}", "naive", cell)), "pooled_beats_naive_normal": len(wins("normal", f"pool{m}", "naive", cell))}
            log(f"   best of {k:2d} on {n}, m = {m:2d}: {len(wr)} / {len(wn)}; RL-2 losers: " + (", ".join(f"{x} (r = {icc[x]:.2f})" for x in lose_r) or "none")
                + "; normal-twin losers: " + (", ".join(f"{x} (r = {icc[x]:.2f})" for x in lose_n) or "none") + "; model predicts a loss at: " + (", ".join(pred) or "none"))
    C["counts"] = counts
    allr = [v["rl2"] for v in counts.values()]; alln = [v["normal_twins"] for v in counts.values()]
    C["range_rl2"] = [min(allr), max(allr)]; C["range_normal_twins"] = [min(alln), max(alln)]
    C["pooled_beats_naive_rl2_range"] = [min(v["pooled_beats_naive_rl2"] for v in counts.values()), max(v["pooled_beats_naive_rl2"] for v in counts.values())]
    C["rl2_loser_set"] = sorted({x for v in counts.values() for x in v["rl2_losers"]}); C["normal_loser_set"] = sorted({x for v in counts.values() for x in v["normal_losers"]})
    C["rl2_losers_also_predicted_or_twin"] = sorted(set(C["rl2_loser_set"]) & (set(C["normal_loser_set"]) | {x for v in counts.values() for x in v["model_predicts_loss"]}))
    log(f"   over the 24 combinations: RL-2 {C['range_rl2'][0]} to {C['range_rl2'][1]} of 19; normal twins {C['range_normal_twins'][0]} to {C['range_normal_twins'][1]} of 19; pooled beats search-time on RL-2 in {C['pooled_beats_naive_rl2_range'][0]} to {C['pooled_beats_naive_rl2_range'][1]} of 19")
    log(f"   landscapes where pooling ever loses on RL-2: {[(x, round(icc[x], 2)) for x in C['rl2_loser_set']]}; on the normal twins: {[(x, round(icc[x], 2)) for x in C['normal_loser_set']]}; RL-2 losers that the twins or the model also give: {C['rl2_losers_also_predicted_or_twin']}")
    res["C_pooled_vs_fresh"] = C

    # ---------------------------------------------------------------- D
    log("\n## D. Fresh seeds against the search-time score: landscapes of 19 (RL-2 / normal twins) in which the fresh mean has the lower RMSE")
    D = {}
    for k, n in CELLS:
        cell = f"k{k}_n{n}"; row = {}
        for m in (3, 5, 7, 10, 11, 15):
            row[str(m)] = {"rl2": len(wins("real", f"fresh{m}", "naive", cell)), "normal_twins": len(wins("normal", f"fresh{m}", "naive", cell))}
        D[cell] = row; log(f"   best of {k:2d} on {n}: " + "; ".join(f"m = {m}: {row[str(m)]['rl2']} / {row[str(m)]['normal_twins']}" for m in (3, 5, 7, 10, 11, 15)) + f"   [m = n + 2 = {n + 2}: {row[str(n + 2)]['rl2']} of 19]")
    D["m_equals_n_plus_2"] = {f"k{k}_n{n}": D[f"k{k}_n{n}"][str(n + 2)]["rl2"] for k, n in CELLS}
    D["m_equals_n"] = {f"k{k}_n{n}": D[f"k{k}_n{n}"][str(n)]["rl2"] for k, n in CELLS}
    D["m3_after_n5"] = [D[f"k{k}_n5"]["3"]["rl2"] for k in (4, 8, 16)]
    res["D_fresh_vs_search_time"] = D

    # ---------------------------------------------------------------- E
    log("\n## E. RL-3 (main variant): inflation in own standard errors, median over landscapes, six small-search cells")
    fail = {}
    for line in open("pilots/out/rev7_rl3_cache.log"):
        mm = re.match(r"main\s+(\S+)\s+(\S+)\s+shape.*?failed-at-end ([\d.]+)%", line)
        if mm: fail[f"{mm.group(1)}_{mm.group(2)}"] = float(mm.group(3))
    P3 = json.load(open("pilots/out/rev7_inflation_rl3.json"))["per_landscape"]["RL-3:main"]; names = [p["name"] for p in P3]
    assert len(fail) == 38 and sorted(fail) == sorted(names), (len(fail), sorted(set(names) ^ set(fail))[:5])
    heavy = sorted([x for x in names if fail[x] >= 25.0], key=lambda x: fail[x]); E = {"failed_at_end_pct": fail, "landscapes_25pct_or_more": {x: fail[x] for x in heavy}}
    log(f"   landscapes with 25% or more of the final returns imputed: {len(heavy)}: " + ", ".join(f"{x} {fail[x]:.1f}%" for x in heavy))

    def own(sub):
        out = []
        for k, n in CELLS:
            v = [p["cells"][f"k{k}_n{n}"]["meas_raw"] / p["cells"][f"k{k}_n{n}"]["se"] for p in P3 if p["name"] in sub and p["cells"][f"k{k}_n{n}"]["se"] > 0]; out.append(float(np.median(v)))
        return out
    for lab, sub in (("all 38", set(names)), (f"the {38 - len(heavy)} with under 25% imputed", set(names) - set(heavy)), (f"the {len(heavy)} with 25% or more", set(heavy))):
        v = own(sub); E[lab] = v; log(f"   {lab}: " + ", ".join(f"{x:.3f}" for x in v) + f"   (cells best of 4, 8, 16 on 3 and 5 seeds in the order (4,3), (4,5), (8,3), (8,5), (16,3), (16,5)); range {min(v):.2f} to {max(v):.2f}")
    res["E_rl3"] = E

    # ---------------------------------------------------------------- F
    log("\n## F. Seeds per configuration at 15 runs under the normal model, at each landscape's own single-run reliability: percentile rank, n seeds minus one seed")
    R12 = json.load(open("pilots/out/rev7_inflation_rl12.json"))["per_landscape"]; rng = np.random.default_rng(9); NREP = 400000
    Zm = rng.standard_normal((NREP, 15)); Ze = rng.standard_normal((NREP, 15)); ar = np.arange(NREP); F = {}
    meas = {"RL-1": {2: (-0.042, "+0.022 to +0.027"), 3: (-0.074, "+0.030 to +0.039"), 5: (-0.143, "+0.037 to +0.053")},
            "RL-2": {2: (-0.010, "+0.053 to +0.056"), 3: (-0.029, "+0.076 to +0.081"), 5: (-0.090, "+0.097 to +0.107")}}      # Table 7 (rev7_seedcost.log)

    def erank(r, n):
        k = 15 // n; r = min(max(r, 1e-6), 1 - 1e-6); X = math.sqrt(r) * Zm[:, :k] + math.sqrt((1 - r) / n) * Ze[:, :k]
        return float(stats.norm.cdf(Zm[ar, np.argmax(X, 1)]).mean())
    log("| Collection | Seeds n | Configurations | normal model: cost, mean over landscapes | order-statistics part k/(k+1) | normal model: bought back | measured cost (Table 7) | measured bought back (Table 7) | at the median reliability only |"); log("|---|---|---|---|---|---|---|---|---|")
    for coll in ("RL-1", "RL-2"):
        iccs = [p["icc"] for p in R12[coll]]; r_med = float(np.median(iccs)); one = np.array([erank(r, 1) for r in iccs]); one_med = erank(r_med, 1); F[coll] = {"median_reliability": r_med, "n_landscapes": len(iccs)}
        for n in (2, 3, 5):
            k = 15 // n; cost = float((np.array([erank(r, n) for r in iccs]) - one).mean()); osp = k / (k + 1) - 15 / 16; cm = erank(r_med, n) - one_med
            F[coll][str(n)] = {"configurations": k, "model_cost_mean": cost, "order_statistics_part": osp, "model_bought_back": cost - osp, "model_cost_at_median_r": cm, "measured_cost": meas[coll][n][0], "measured_bought_back": meas[coll][n][1]}
            log(f"| {coll} | {n} | {k} | {cost:+.3f} | {osp:+.4f} | {cost - osp:+.3f} | {meas[coll][n][0]:+.3f} | {meas[coll][n][1]} | {cm:+.3f} (r = {r_med:.2f}) |")
    res["F_seeds_normal_model"] = F

    json.dump(res, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".log", "w").write("\n".join(_lines) + "\n")


if __name__ == "__main__":
    main()
