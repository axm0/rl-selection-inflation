"""Four digests of saved outputs.

Run:  python -I pilots/rev11_digest.py
Writes pilots/out/rev11_digest.json and pilots/out/rev11_digest.log. Reads saved outputs only: no landscape is
loaded and no search is replayed. CPU only, a few seconds.

C  Section 4.1, "the fresh mean has lower error than the search-time score in 16 of 19 landscapes" (m = n).
   From rev6_reporting.json: per landscape and cell the two root-mean-square errors and their Monte Carlo standard
   errors (40 blocks of 250 seed permutations). A difference is "beyond Monte Carlo error" when it exceeds two
   standard errors of the difference, taken as the root sum of squares of the two saved standard errors (the rule
   of rev8_tables.count2 and rev9_rankings). The two errors come from the same repetitions, so this standard error
   is an approximation. Stability of the count: each landscape's difference is redrawn from a normal
   distribution with that mean and standard error, 20,000 times, and the count of wins recomputed.
   Also the count at two more fresh seeds than selection seeds (m = n + 2).
D  Table 7: medians over landscapes of the cost of n seeds against one at 15 runs (rev7_seedcost.json), beside the means.
E  Table 6, equal searches: the wrong-order rate of two tuned winners under three reports (search-time, fresh,
   pooled = the n selection seeds and n fresh seeds together), median and mean over environments, with an exact tie
   charged as half (rev8_pairs_*.json, the rates of rev8_tables.json) and not charged (rev8b_ties_rl2.json,
   rev9_ties_rl1b.json); per-environment counts beyond Monte Carlo error for each pair of reports.
   Layouts: RL-2 (20 non-truth, 30 truth seeds) and RL-1b (RL-1 with 6 non-truth and 4 truth seeds, the only RL-1
   layout with fresh seeds at three seeds per configuration).
F  Section 4.2: the mixed-model test of coverage without selection against the normal-data baseline and against the
   nominal 0.95 (rev9_hier7.json): Holm-adjusted p-values of the six cells in the family of 30 comparisons.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev11_digest"
CELLS = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]
J = lambda f: json.load(open("pilots/out/" + f))


def part_c(log):
    P = J("rev6_reporting.json")["per_landscape"]; rng = np.random.default_rng(11); res = {}; tab = []
    for k, n in CELLS:
        key = f"k{k}_n{n}"; o = {}
        for tag, m in (("m_eq_n", n), ("m_eq_n_plus_2", n + 2)):
            names = [l["name"] for l in P]; c = [l["real"]["cells"][key] for l in P]
            a = np.array([x["rmse_naive_raw"] for x in c]); sa = np.array([x["rmse_naive_raw_se"] for x in c])
            b = np.array([x[f"rmse_fresh{m}_raw"] for x in c]); sb = np.array([x[f"rmse_fresh{m}_raw_se"] for x in c])
            d = b - a; s = np.hypot(sa, sb); z = d / s
            draws = (d[None, :] + s[None, :] * rng.standard_normal((20000, len(d))) < 0).sum(1); vals, cnt = np.unique(draws, return_counts=True)
            o[tag] = {"m": m, "fresh_lower": int((d < 0).sum()), "fresh_lower_2mcse": int((z < -2).sum()), "fresh_higher_2mcse": int((z > 2).sum()), "within_2mcse": int((np.abs(z) <= 2).sum()),
                      "losing": [{"name": names[i], "ratio_fresh_over_search": float(b[i] / a[i]), "diff_over_mcse": float(z[i]), "reliability": float(P[i]["icc"])} for i in np.flatnonzero(d >= 0)],
                      "within": [names[i] for i in np.flatnonzero(np.abs(z) <= 2)], "largest_rel_mcse_of_diff": float(np.max(s / a)),
                      "count_distribution": {int(v): float(q / 20000) for v, q in zip(vals, cnt)}, "count_mode_share": float(cnt.max() / 20000), "count_range": [int(vals.min()), int(vals.max())]}
        res[key] = o; e = o["m_eq_n"]
        tab.append([f"best of {k}", n, f"{e['fresh_lower']} of 19", e["fresh_lower_2mcse"], e["fresh_higher_2mcse"], e["within_2mcse"],
                    "; ".join(f"{x['name']} (ratio {x['ratio_fresh_over_search']:.3f}, {x['diff_over_mcse']:+.1f} MCSE)" for x in e["losing"]),
                    ", ".join(f"{v}: {100 * q:.1f}%" for v, q in sorted(e["count_distribution"].items())), f"{o['m_eq_n_plus_2']['fresh_lower']} of 19 ({o['m_eq_n_plus_2']['fresh_lower_2mcse']} beyond)"])
    log("\n## C. Fresh mean at m = n against the search-time score, RL-2: landscapes of 19 with the lower root-mean-square error\n")
    c6.md(log, ["Search", "Seeds", "fresh lower", "lower beyond 2 MCSE", "higher beyond 2 MCSE", "within 2 MCSE", "landscapes where fresh is not lower (error ratio fresh / search-time, difference in MCSE)", "count of wins when each difference is redrawn within its MCSE", "at m = n + 2"], tab)
    allc = [res[f"k{k}_n{n}"]["m_eq_n"] for k, n in CELLS]
    res["summary"] = {"fresh_lower": [e["fresh_lower"] for e in allc], "fresh_lower_2mcse": [e["fresh_lower_2mcse"] for e in allc], "fresh_higher_2mcse": [e["fresh_higher_2mcse"] for e in allc],
                      "losing_union": sorted({x["name"] for e in allc for x in e["losing"]}), "losing_all_six": sorted(set.intersection(*[{x["name"] for x in e["losing"]} for e in allc])),
                      "losing_ratio_range": [min(x["ratio_fresh_over_search"] for e in allc for x in e["losing"]), max(x["ratio_fresh_over_search"] for e in allc for x in e["losing"])],
                      "count_mode_share": [e["count_mode_share"] for e in allc], "count_range": [min(e["count_range"][0] for e in allc), max(e["count_range"][1] for e in allc)],
                      "largest_rel_mcse_of_diff": max(e["largest_rel_mcse_of_diff"] for e in allc),
                      "plus2_fresh_lower": [res[f"k{k}_n{n}"]["m_eq_n_plus_2"]["fresh_lower"] for k, n in CELLS], "plus2_fresh_lower_2mcse": [res[f"k{k}_n{n}"]["m_eq_n_plus_2"]["fresh_lower_2mcse"] for k, n in CELLS]}
    log("\nsummary: " + json.dumps(res["summary"]))
    return res


def part_d(log):
    sc = J("rev7_seedcost.json"); res = {}; tab = []
    for coll in ("RL-1", "RL-2"):
        L = sc["per_landscape"][coll]
        for n in (2, 3, 5):
            o = {}
            for unit in ("sd", "rank"):
                g = lambda a: np.array([l["res"][f"{unit}|{a}|n{n}|B15"][0] for l in L])
                v = g("cost"); S = sc["summary"][f"{coll}|{unit}|n{n}|B15"]
                assert abs(float(np.median(v)) - S["cost_median"]) < 1e-12 and abs(float(v.mean()) - S["cost_mean"][0]) < 1e-12
                o[unit] = {"cost_mean": float(v.mean()), "cost_median": float(np.median(v)), "n_better": int((v > 0).sum()), "n": len(v),
                           "os_median": sorted([float(np.median(g("os_hi"))), float(np.median(g("os_lo")))]), "os_mean": sorted([float(g("os_hi").mean()), float(g("os_lo").mean())])}
            res[f"{coll}|n{n}"] = o
            tab.append([coll, n, "%+.2f" % o["sd"]["cost_mean"], "%+.2f" % o["sd"]["cost_median"], "%+.2f to %+.2f" % tuple(o["sd"]["os_median"]), "%+.3f" % o["rank"]["cost_mean"], "%+.3f" % o["rank"]["cost_median"], "%+.3f to %+.3f" % tuple(o["rank"]["os_median"])])
    log("\n## D. Table 7: n seeds minus one seed at 15 runs, mean and median over landscapes\n")
    c6.md(log, ["Collection", "Seeds", "return: mean", "return: median", "order-statistics part, medians", "percentile rank: mean", "percentile rank: median", "order-statistics part, medians"], tab)
    return res


def part_e(log):
    res = {}
    for lay, pf, tf in (("RL-2", "rev8_pairs_rl2.json", "rev8b_ties_rl2.json"), ("RL-1b", "rev8_pairs_rl1b.json", "rev9_ties_rl1b.json")):
        P = J(pf); T = J(tf); envs = sorted(P["pairs"]); assert envs == sorted(T["pairs"]) and P["R"] == T["R"]; L = {"environments": len(envs), "R": P["R"], "cells": {}}; tab = []
        for k, n in CELLS:
            key = f"AB|{k}|{k}|{n}"; pc = [P["pairs"][e]["cells"][key] for e in envs]; tc = [T["pairs"][e]["cells"][key] for e in envs]
            if "flip_fresh" not in pc[0]: continue
            o = {}
            for conv, src, pre in (("half", pc, "flip_"), ("strict", tc, "wrong_")):
                v = {r: np.array([c[pre + r][0] for c in src]) for r in ("naive", "fresh", "pooled")}; s = {r: np.array([c[pre + r][1] for c in src]) for r in ("naive", "fresh", "pooled")}
                q = {r: {"median": float(np.median(v[r])), "mean": float(v[r].mean())} for r in v}
                for a, b in (("naive", "fresh"), ("naive", "pooled"), ("fresh", "pooled")):
                    d = v[a] - v[b]; s2 = 2 * np.hypot(s[a], s[b])
                    q[f"{a}_vs_{b}"] = {"worse_2mcse": int((d > s2).sum()), "better_2mcse": int((d < -s2).sum()), "worse_gt3": int((d > 0.03).sum()), "better_gt3": int((d < -0.03).sum()), "median_diff": float(np.median(d))}
                q["tie_max"] = {r: float(max(c["tie_" + r][0] for c in tc)) for r in v}
                o[conv] = q
            L["cells"][f"{k}|{n}"] = o
            for conv in ("half", "strict"):
                q = o[conv]; nf = q["naive_vs_fresh"]; npo = q["naive_vs_pooled"]; fp = q["fresh_vs_pooled"]
                tab.append([f"best of {k}", n, conv] + ["%.1f" % (100 * q[r]["median"]) for r in ("naive", "fresh", "pooled")] + ["%.1f" % (100 * q[r]["mean"]) for r in ("naive", "fresh", "pooled")]
                           + [f"{nf['worse_2mcse']} / {nf['better_2mcse']}", f"{nf['worse_gt3']} / {nf['better_gt3']}", f"{npo['worse_2mcse']} / {npo['better_2mcse']}", f"{fp['worse_2mcse']} / {fp['better_2mcse']}"])
        res[lay] = L
        log(f"\n## E. {lay}: two tuned winners under equal searches, wrong order in % of comparisons, over {len(envs)} environments (half = an exact tie charged as half; strict = not charged)\n")
        c6.md(log, ["Search", "Seeds", "Ties", "search-time, median", "fresh, median", "pooled, median", "search-time, mean", "fresh, mean", "pooled, mean",
                    "search-time worse / better than fresh, > 2 MCSE", "same, > 3 points", "search-time worse / better than pooled, > 2 MCSE", "fresh worse / better than pooled, > 2 MCSE"], tab)
    # agreement with the two digests the paper already quotes
    t8 = J("rev8_tables.json"); r9 = J("rev9_rankings.json")["layouts"]
    for lay, nm in (("RL-2", "pairs_sym_rl2"), ("RL-1b", "pairs_sym_rl1b")):
        for ck, o in res[lay]["cells"].items():
            for r in ("naive", "fresh", "pooled"): assert abs(o["half"][r]["median"] - t8[nm][ck][r][0]) < 1e-12 and abs(o["half"][r]["mean"] - t8[nm][ck][r + "_mean"][0]) < 1e-12, (lay, ck, r)
            for conv in ("half", "strict"):
                c9 = r9[lay]["cells"][ck][conv]; q = o[conv]["naive_vs_fresh"]
                assert abs(o[conv]["naive"]["median"] - c9["naive_median"][0]) < 1e-12 and abs(o[conv]["fresh"]["median"] - c9["fresh_median"][0]) < 1e-12
                assert (q["worse_2mcse"], q["better_2mcse"], q["worse_gt3"], q["better_gt3"]) == (c9["worse_2mcse"], c9["better_2mcse"], c9["worse_gt3"], c9["better_gt3"]), (lay, ck, conv)
    log("\ncheck: medians and means equal rev8_tables.json, and the search-time against fresh counts equal rev9_rankings.json, in every cell")
    for lay in res:
        cs = res[lay]["cells"]
        res[lay]["pooled_lowest_median_half"] = int(sum(o["half"]["pooled"]["median"] < min(o["half"]["naive"]["median"], o["half"]["fresh"]["median"]) for o in cs.values()))
        res[lay]["pooled_lowest_median_strict"] = int(sum(o["strict"]["pooled"]["median"] < min(o["strict"]["naive"]["median"], o["strict"]["fresh"]["median"]) for o in cs.values()))
        res[lay]["n_cells"] = len(cs)
        log(f"{lay}: pooled has the lowest median in {res[lay]['pooled_lowest_median_half']} of {len(cs)} cells with ties as half and in {res[lay]['pooled_lowest_median_strict']} with ties not charged")
    return res


def part_f(log):
    F = J("rev9_hier7.json")["families"]; res = {}
    for tag, fam in (("against_normal_baseline", "coverage without selection against the normal-data baseline"), ("against_nominal_0.95", "as_fixed_in_rev7_hier (coverage without selection against 0.95)")):
        rows = [r for r in F[fam]["7"]["rows"] if r["q"] == "Q4"]; assert len(rows) == 6 and len(F[fam]["7"]["rows"]) == 30
        ps = sorted(r["p_holm"] for r in rows)
        res[tag] = {"p_holm_sorted": ps, "n_below_0.05": int(sum(p < 0.05 for p in ps)), "family_size": 30, "df": 7,
                    "rows": [{a: r[a] for a in r if isinstance(r[a], (int, float, str))} for r in rows]}
        log(f"{tag}: Holm-adjusted p of the six cells (family of 30, 7 df): " + ", ".join("%.4f" % p for p in ps) + f"; below 0.05: {res[tag]['n_below_0.05']} of 6")
    return res


def main():
    log = c6.Log(OUT + ".log"); res = {"C_fresh_vs_search_time": part_c(log), "D_table7_medians": part_d(log), "E_equal_searches": part_e(log)}
    log("\n## F. Coverage without selection (Section 4.2), mixed model\n"); res["F_coverage_tests"] = part_f(log)
    json.dump(c6.jsonable(res), open(OUT + ".json", "w"), indent=1); log(f"\nwrote {OUT}.json")


if __name__ == "__main__":
    main()
