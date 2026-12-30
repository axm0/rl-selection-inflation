"""Digests of saved outputs.

Run:  python -I pilots/rev12_digest.py
Writes pilots/out/rev12_digest.json and pilots/out/rev12_digest.log. Reads saved outputs only: no landscape is
loaded and no search is replayed. CPU only, about a second.

A  Table 6, block 1 (two algorithms, equal searches; an exact tie in the reports charged as half): for every cell
   with fresh seeds, the median and the mean over environments of the rate of misordered winners under the three
   reports, and the difference search-time minus fresh: its mean over environments with the environment-resampling
   range saved in rev8_tables.json (percentile bootstrap, 4,000 resamples of environments), its median, and every
   environment's own difference with the two saved Monte Carlo standard errors. These replace the counts "beyond
   Monte Carlo error" of an earlier draft: the per-environment list shows what those counts counted.
   Layouts: RL-2 (20 non-truth, 30 truth seeds); RL-1b (6 non-truth, 4 truth seeds; the RL-1 layout with fresh seeds).
B  Table 6, block 2 (best of 16 against best of 4): mean and median over the combinations of favoured algorithm and
   environment of: favoured winner reported ahead (search-time, fresh), truly ahead, reported ahead and truly behind.
   Means and their ranges are read from rev8_tables.json and recomputed from rev8_pairs_*.json; the same with exact
   ties not charged from rev8b_ties_rl2.json and rev9_ties_rl1b.json. Layouts RL-2, RL-1b and RL-1 (main layout,
   5 non-truth and 5 truth seeds, no fresh seeds at three seeds per configuration).
C  Exact ties in the truth. rev8_common.compare decides an exact tie between the two winners' truths
   by a fair coin (sgn(dt, tol, rng)) and saves its share as tie_true. Per layout and cell: the share of
   comparisons with tied truths, mean, median and largest over environments, for equal searches and for 16 against 4.
D  Section 5 text: ranges over cells of the medians and means quoted in the text; pooled lowest.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev12_digest"
CELLS = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]
J = lambda f: json.load(open("pilots/out/" + f))
LAYOUTS = (("RL-2", "rev8_pairs_rl2.json", "rev8b_ties_rl2.json", "rl2"), ("RL-1b", "rev8_pairs_rl1b.json", "rev9_ties_rl1b.json", "rl1b"), ("RL-1", "rev8_pairs_rl1.json", "rev8b_ties_rl1.json", "rl1"))
pc = lambda x: "%.1f" % (100 * x)
pcs = lambda x: "%+.1f" % (100 * x)


def part_a(log, T8):
    res = {}
    for lay, pf, tf, tag in LAYOUTS[:2]:
        P = J(pf); envs = sorted(P["pairs"]); L = {"environments": len(envs), "R": P["R"], "cells": {}}; tab = []
        for k, n in CELLS:
            cs = [P["pairs"][e]["cells"][f"AB|{k}|{k}|{n}"] for e in envs]
            if "flip_fresh" not in cs[0]: continue
            v = {r: np.array([c["flip_" + r][0] for c in cs]) for r in ("naive", "fresh", "pooled")}; s = {r: np.array([c["flip_" + r][1] for c in cs]) for r in ("naive", "fresh", "pooled")}
            d = v["naive"] - v["fresh"]; t = T8[f"pairs_sym_{tag}"][f"{k}|{n}"]
            for r in v: assert abs(np.median(v[r]) - t[r][0]) < 1e-12 and abs(v[r].mean() - t[r + "_mean"][0]) < 1e-12, (lay, k, n, r)
            assert abs(d.mean() - t["naive_minus_fresh_mean"][0]) < 1e-12 and abs(np.median(d) - t["naive_minus_fresh"][0]) < 1e-12
            o = {"median": {r: float(np.median(v[r])) for r in v}, "mean": {r: float(v[r].mean()) for r in v},
                 "mean_range": {r: [float(x) for x in t[r + "_mean"][1:]] for r in v},
                 "diff_naive_minus_fresh": {"mean": float(d.mean()), "mean_range": [float(x) for x in t["naive_minus_fresh_mean"][1:]], "median": float(np.median(d)), "median_range": [float(x) for x in t["naive_minus_fresh"][1:]],
                                            "min": float(d.min()), "max": float(d.max()), "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()),
                                            "n_above_1_point": int((d > 0.01).sum()), "n_below_minus_1_point": int((d < -0.01).sum())},
                 "per_environment": [{"env": e, "naive": float(a), "fresh": float(b), "pooled": float(p), "diff": float(x), "mcse_naive": float(sa), "mcse_fresh": float(sb)}
                                     for e, a, b, p, x, sa, sb in zip(envs, v["naive"], v["fresh"], v["pooled"], d, s["naive"], s["fresh"])]}
            L["cells"][f"{k}|{n}"] = o; q = o["diff_naive_minus_fresh"]
            tab.append([f"best of {k}", n] + [pc(o["median"][r]) for r in ("naive", "fresh", "pooled")] + [pc(o["mean"][r]) for r in ("naive", "fresh", "pooled")]
                       + ["%s [%s, %s]" % (pcs(q["mean"]), pcs(q["mean_range"][0]), pcs(q["mean_range"][1])), pcs(q["median"]), f"{q['n_above_1_point']} / {q['n_below_minus_1_point']}", "%s to %s" % (pcs(q["min"]), pcs(q["max"]))])
        res[lay] = L
        log(f"\n## A. {lay}: two tuned winners under equal searches, misordered in % of comparisons, exact tie in the reports charged as half; {len(envs)} environments\n")
        c6.md(log, ["Search", "Seeds", "search-time, median", "fresh, median", "pooled, median", "search-time, mean", "fresh, mean", "pooled, mean",
                    "search-time minus fresh, mean over environments [environment-resampling range], points", "same, median", "environments above +1 point / below -1 point", "smallest to largest environment"], tab)
        for ck in ("16|3", "16|5"):
            if ck not in L["cells"]: continue
            pe = sorted(L["cells"][ck]["per_environment"], key=lambda x: -x["diff"])
            log(f"\n{lay}, best of {ck.replace('|', ' on ')} seeds: search-time minus fresh by environment, points (Monte Carlo standard errors of the two rates in brackets): "
                + "; ".join(f"{x['env']} {pcs(x['diff'])} ({100 * x['mcse_naive']:.2f}, {100 * x['mcse_fresh']:.2f})" for x in pe))
    return res


def part_b(log, T8):
    res = {}; tab = []
    for lay, pf, tf, tag in LAYOUTS:
        P = J(pf); T = J(tf); envs = sorted(P["pairs"]); assert envs == sorted(T["pairs"]); L = {"environments": len(envs), "combinations": 2 * len(envs), "cells": {}}
        for n in (3, 5):
            key = f"16|4|{n}"; t = T8[f"pairs_asym_{tag}"][key]
            cs = [P["pairs"][e]["cells"][f"{o}|16|4|{n}"] for e in envs for o in ("AB", "BA")]; ts = [T["pairs"][e]["cells"][f"{o}|16|4|{n}"] for e in envs for o in ("AB", "BA")]
            o = {}
            for a in ("win_naive", "win_true", "win_fresh", "falsewin_naive", "falsewin_fresh"):
                if a not in cs[0]: o[a] = None; assert not np.isfinite(t[a][0]); continue
                v = np.array([c[a][0] for c in cs]); assert abs(v.mean() - t[a][0]) < 1e-12, (lay, key, a)
                o[a] = {"mean": float(v.mean()), "mean_range": [float(x) for x in t[a][1:]], "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
            for a in ("falsewin_naive", "falsewin_fresh"):
                o[a + "_ties_not_charged"] = float(np.mean([c[a][0] for c in ts])) if a in ts[0] else None
            o["win_naive_minus_win_true_mean"] = o["win_naive"]["mean"] - o["win_true"]["mean"]
            o["win_fresh_minus_win_true_mean"] = None if o["win_fresh"] is None else o["win_fresh"]["mean"] - o["win_true"]["mean"]
            L["cells"][key] = o; f = lambda x, a="mean": "n/a" if x is None else pc(x[a]); g = lambda x: "n/a" if x is None else pc(x)
            tab.append([lay, n, f(o["win_naive"]), f(o["win_true"]), f(o["win_fresh"]), f(o["falsewin_naive"]), f(o["falsewin_fresh"]), g(o["falsewin_naive_ties_not_charged"]), g(o["falsewin_fresh_ties_not_charged"]),
                        f(o["win_naive"], "median"), f(o["win_true"], "median"), f(o["win_fresh"], "median")])
        res[lay] = L
    log("\n## B. Best of 16 against best of 4: the favoured winner, % of comparisons; means over the combinations of favoured algorithm and environment (18 on RL-2, 42 on RL-1)\n")
    c6.md(log, ["Layout", "Seeds", "reported ahead", "truly ahead", "reported ahead on fresh seeds", "reported ahead, truly behind", "same on fresh seeds", "reported ahead, truly behind, ties not charged", "same on fresh seeds",
                "median: reported ahead", "median: truly ahead", "median: reported ahead on fresh"], tab)
    return res


def part_c(log):
    res = {}; tab = []
    for lay, pf, tf, tag in LAYOUTS:
        P = J(pf); envs = sorted(P["pairs"]); L = {}
        for n in (3, 5):
            for k1, k2 in ((4, 4), (8, 8), (16, 16), (16, 4)):
                ors = ("AB",) if k1 == k2 else ("AB", "BA")
                v = np.array([P["pairs"][e]["cells"][f"{o}|{k1}|{k2}|{n}"]["tie_true"][0] for e in envs for o in ors]); nm = [e for e in envs for o in ors]
                L[f"{k1}|{k2}|{n}"] = {"mean": float(v.mean()), "median": float(np.median(v)), "max": float(v.max()), "argmax": nm[int(v.argmax())], "n_above_1_percent": int((v > 0.01).sum()), "n": len(v)}
                q = L[f"{k1}|{k2}|{n}"]; tab.append([lay, f"{k1} against {k2}", n, "%.2f" % (100 * q["mean"]), "%.2f" % (100 * q["median"]), "%.1f" % (100 * q["max"]), q["argmax"], f"{q['n_above_1_percent']} of {q['n']}"])
        eq = [L[f"{k}|{k}|{n}"] for k in (4, 8, 16) for n in (3, 5)]
        L["equal_searches_six_cells"] = {"mean_min": min(x["mean"] for x in eq), "mean_max": max(x["mean"] for x in eq), "max_max": max(x["max"] for x in eq),
                                         "best_of_16_max": max(L[f"16|16|{n}"]["max"] for n in (3, 5)), "best_of_4_max": max(L[f"4|4|{n}"]["max"] for n in (3, 5))}
        res[lay] = L
    log("\n## C. Comparisons in which the two winners' truths are exactly equal (decided by a fair coin in rev8_common.compare), % of comparisons over environments\n")
    c6.md(log, ["Layout", "Searches", "Seeds", "mean", "median", "largest", "environment of the largest", "environments above 1%"], tab)
    for lay in res:
        e = res[lay]["equal_searches_six_cells"]
        log(f"{lay}, equal searches, six cells: mean over environments {100 * e['mean_min']:.2f}% to {100 * e['mean_max']:.2f}%; largest single environment {100 * e['max_max']:.1f}% (best of 4: {100 * e['best_of_4_max']:.1f}%, best of 16: {100 * e['best_of_16_max']:.1f}%)")
    return res


def part_d(log, A):
    res = {}
    for lay in A:
        cs = A[lay]["cells"]; o = {}
        for stat in ("median", "mean"):
            for r in ("naive", "fresh", "pooled"):
                v = [c[stat][r] for c in cs.values()]; o[f"{stat}_{r}_range"] = [min(v), max(v)]
        dm = [c["diff_naive_minus_fresh"]["mean"] for c in cs.values()]; o["diff_mean_range"] = [min(dm), max(dm)]
        o["pooled_lowest_median_cells"] = int(sum(c["median"]["pooled"] < min(c["median"]["naive"], c["median"]["fresh"]) for c in cs.values()))
        o["pooled_lowest_mean_cells"] = int(sum(c["mean"]["pooled"] < min(c["mean"]["naive"], c["mean"]["fresh"]) for c in cs.values())); o["n_cells"] = len(cs)
        o["diff_mean_range_excludes_zero_cells"] = [ck for ck, c in cs.items() if c["diff_naive_minus_fresh"]["mean_range"][0] > 0 or c["diff_naive_minus_fresh"]["mean_range"][1] < 0]
        res[lay] = o
        log(f"{lay}: over its {len(cs)} cells with fresh seeds, medians: search-time {pc(o['median_naive_range'][0])} to {pc(o['median_naive_range'][1])}, fresh {pc(o['median_fresh_range'][0])} to {pc(o['median_fresh_range'][1])}, "
            f"pooled {pc(o['median_pooled_range'][0])} to {pc(o['median_pooled_range'][1])}; means: search-time {pc(o['mean_naive_range'][0])} to {pc(o['mean_naive_range'][1])}, fresh {pc(o['mean_fresh_range'][0])} to {pc(o['mean_fresh_range'][1])}, "
            f"pooled {pc(o['mean_pooled_range'][0])} to {pc(o['mean_pooled_range'][1])}; mean difference search-time minus fresh {pcs(o['diff_mean_range'][0])} to {pcs(o['diff_mean_range'][1])} points; "
            f"pooled lowest by median in {o['pooled_lowest_median_cells']} and by mean in {o['pooled_lowest_mean_cells']} of {len(cs)} cells; cells whose range of the mean difference excludes zero: {o['diff_mean_range_excludes_zero_cells']}")
    return res


def main():
    log = c6.Log(OUT + ".log"); T8 = J("rev8_tables.json"); res = {}
    res["A_equal_searches"] = part_a(log, T8); res["B_unequal_searches"] = part_b(log, T8); res["C_truth_ties"] = part_c(log)
    log("\n## D. Ranges over cells quoted in Section 5\n"); res["D_section5_ranges"] = part_d(log, res["A_equal_searches"])
    json.dump(c6.jsonable(res), open(OUT + ".json", "w"), indent=1); log(f"\nwrote {OUT}.json")


if __name__ == "__main__":
    main()
