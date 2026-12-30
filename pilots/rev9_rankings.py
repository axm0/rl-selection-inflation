"""Does a search-time score rank two equally tuned algorithms worse than fresh seeds? Counts per
environment, with exact ties reported separately, for both collections.

Reads saved outputs only (no landscape is loaded, nothing is simulated here):
  pilots/out/rev8_pairs_{rl2,rl1,rl1b}.json   the pair comparisons of rev8_pairs.py; an exact tie between two reported
                                               scores gets a random sign there, i.e. is charged as half a wrong ranking
  pilots/out/rev8b_ties_{rl2,rl1}.json         the same repetitions with ties as their own outcome (rev8b_ties.py)
  pilots/out/rev9_ties_rl1b.json               the same for the RL-1b layout (rev9_ties_rl1b.py)
Layouts: RL-2 (20 non-truth, 30 truth seeds; fresh seeds at n = 1, 3, 5), RL-1 (5, 5; fresh seeds at n = 1 only) and
RL-1b (6, 4; fresh seeds at n = 1 and 3; a noisier truth).

Three conventions for one comparison of two winners, per report (search-time = "naive", fresh):
  half      a tie between the two reported scores (or between the two truths) is charged as half a wrong ranking.
            Value used: the saved coin-flip rate flip_<report> of rev8_pairs (what the table of equal searches prints).
  strict    wrong = the reported scores differ, the truths differ, and the signs disagree; a tie is not charged.
            Denominator: ALL comparisons (so tie + wrong + right + truth-tie = 1).
  ranked    wrong / (comparisons in which the two reported scores differ): ties leave the denominator.
For every equal-search cell (k against k, k in 4, 8, 16; n in 1, 3, 5) with fresh seeds:
  per environment the two rates, their difference search-time minus fresh, and its Monte Carlo standard error
  (root sum of squares of the two saved standard errors, the rule of rev8_tables.count2);
  environments in which search-time is worse / better than fresh by more than 3 points, and by more than 2 MCSE;
  the same counts among "informative" environments (at least one of the two half-charged rates is 0.5% or more);
  median and mean over environments with environment-resampled 95% intervals (rev8_common.boot, 4000 resamples).
Also: the unequal 16 against 4 "reported ahead but truly behind" share with ties charged and not charged; and the
Welch test's zero-variance share (both winners have zero variance) for the equal cells.

Run from the project root:  python -I pilots/rev9_rankings.py
Writes pilots/out/rev9_rankings.json and pilots/out/rev9_rankings.log. CPU only, a few seconds.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev8_common as c8

OUT = "pilots/out/rev9_rankings"
PAIRS = {"RL-2": "pilots/out/rev8_pairs_rl2.json", "RL-1": "pilots/out/rev8_pairs_rl1.json", "RL-1b": "pilots/out/rev8_pairs_rl1b.json"}
TIES = {"RL-2": "pilots/out/rev8b_ties_rl2.json", "RL-1": "pilots/out/rev8b_ties_rl1.json", "RL-1b": "pilots/out/rev9_ties_rl1b.json"}
KS = (4, 8, 16); NS = (1, 3, 5); THRESH = 0.03; INFORMATIVE = 0.005
_lines = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s); _lines.append(s)


def b3(v, stat=np.nanmedian):
    p, lo, hi = c8.boot(np.asarray(v, float), stat=stat); return [p, lo, hi]


def f3(t): return "%.1f [%.1f, %.1f]" % tuple(100 * x for x in t)


def rates(pc, tc, rep):
    """(half, se), (strict, se), (ranked, se), tie share for one cell and report; None if the report is absent."""
    if f"flip_{rep}" not in pc: return None
    return {"half": pc[f"flip_{rep}"], "strict": tc[f"wrong_{rep}"], "ranked": tc[f"wrong_given_ranked_{rep}"], "tie": tc[f"tie_{rep}"],
            "half_exact": [tc[f"wrong_{rep}"][0] + (1 - tc[f"wrong_{rep}"][0] - tc[f"right_{rep}"][0]) / 2, 0.0]}


def main():
    res = {"conventions": "half = saved coin-flip rate; strict = wrong, ties not charged, share of all comparisons; ranked = wrong among comparisons with a reported ranking",
           "threshold_points": 100 * THRESH, "informative_rule": f"either half-charged rate >= {INFORMATIVE}", "layouts": {}}
    for lay in ("RL-2", "RL-1", "RL-1b"):
        P = json.load(open(PAIRS[lay])); T = json.load(open(TIES[lay])); envs = sorted(P["pairs"]); assert envs == sorted(T["pairs"]) and P["R"] == T["R"]
        log(f"\n## {lay}: {len(envs)} environments with two algorithms; R = {P['R']}; non-truth seeds {P['npool']}")
        # same repetitions: the tie rates of the two files must agree exactly
        worst = max(abs(P["pairs"][e]["cells"][c][f"tie_{r}"][0] - T["pairs"][e]["cells"][c][f"tie_{r}"][0])
                    for e in envs for c in P["pairs"][e]["cells"] for r in ("naive", "fresh") if f"tie_{r}" in P["pairs"][e]["cells"][c])
        log(f"check: largest |tie rate in the pairs file - tie rate in the ties file| = {worst:.1e} (0 expected: same repetitions)")
        L = {"environments": envs, "cells": {}}
        for n in NS:
            for k in KS:
                key = f"AB|{k}|{k}|{n}"; per = {}
                for e in envs:
                    pc, tc = P["pairs"][e]["cells"][key], T["pairs"][e]["cells"][key]
                    per[e] = {"naive": rates(pc, tc, "naive"), "fresh": rates(pc, tc, "fresh"), "abs_true_gap_top": abs(pc["d_true"][0]) / P["pairs"][e]["s_top_pair"],          # |mean true difference|, the ordering of Figure 4a
                              "mean_abs_true_gap_top": pc["absd_true"][0] / P["pairs"][e]["s_top_pair"],
                              "zero_se_naive": pc.get("zero_se_naive", [float("nan")])[0], "tie_true": tc["tie_true"][0]}
                cell = {"per_env": per, "has_fresh": per[envs[0]]["fresh"] is not None}
                for conv in ("half", "strict", "ranked"):
                    a = np.array([per[e]["naive"][conv][0] for e in envs]); sa = np.array([per[e]["naive"][conv][1] for e in envs])
                    o = {"naive_median": b3(a), "naive_mean": b3(a, np.nanmean), "naive_max": float(np.nanmax(a)), "naive_max_env": envs[int(np.nanargmax(a))]}
                    if cell["has_fresh"]:
                        b = np.array([per[e]["fresh"][conv][0] for e in envs]); sb = np.array([per[e]["fresh"][conv][1] for e in envs]); d = a - b; s2 = 2 * np.hypot(sa, sb)
                        inf = np.array([max(per[e]["naive"]["half"][0], per[e]["fresh"]["half"][0]) >= INFORMATIVE for e in envs])
                        o.update({"fresh_median": b3(b), "fresh_mean": b3(b, np.nanmean), "diff_median": b3(d), "diff_mean": b3(d, np.nanmean),
                                  "worse_gt3": int((d > THRESH).sum()), "better_gt3": int((d < -THRESH).sum()),
                                  "worse_2mcse": int((d > s2).sum()), "better_2mcse": int((d < -s2).sum()),
                                  "informative": int(inf.sum()), "worse_informative": int(((d > 0) & inf).sum()), "better_informative": int(((d < 0) & inf).sum()),
                                  "worse_2mcse_informative": int(((d > s2) & inf).sum()), "better_2mcse_informative": int(((d < -s2) & inf).sum()),
                                  "largest_diff": float(np.nanmax(d)), "largest_diff_env": envs[int(np.nanargmax(d))], "smallest_diff": float(np.nanmin(d)), "smallest_diff_env": envs[int(np.nanargmin(d))],
                                  "diff_per_env": {e: float(x) for e, x in zip(envs, d)}})
                    cell[conv] = o
                cell["tie_naive_max"] = max(per[e]["naive"]["tie"][0] for e in envs)
                cell["envs_tie_naive_above_5pct"] = [e for e in envs if per[e]["naive"]["tie"][0] > 0.05]
                cell["zero_se_naive_median"] = float(np.nanmedian([per[e]["zero_se_naive"] for e in envs])); cell["zero_se_naive_max"] = float(np.nanmax([per[e]["zero_se_naive"] for e in envs])) if n > 1 else float("nan")
                L["cells"][f"{k}|{n}"] = cell
        res["layouts"][lay] = L

        log(f"\n### {lay}: equal searches, wrong rankings in %, median over environments [environments resampled]; then the per-environment counts search-time against fresh")
        log("| Search | Seeds | Convention | search-time median | fresh median | difference, median | search-time mean | fresh mean | difference, mean | worse / better by > 3 points | worse / better by > 2 MCSE | informative environments | of those: worse / better (any size) | largest difference (environment) |")
        log("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for n in NS:
            for k in KS:
                cell = L["cells"][f"{k}|{n}"]
                for conv in ("half", "strict", "ranked"):
                    o = cell[conv]
                    if cell["has_fresh"]:
                        log(f"| {k} v {k} | {n} | {conv} | {f3(o['naive_median'])} | {f3(o['fresh_median'])} | {f3(o['diff_median'])} | {f3(o['naive_mean'])} | {f3(o['fresh_mean'])} | {f3(o['diff_mean'])} | "
                            f"{o['worse_gt3']} / {o['better_gt3']} of {len(envs)} | {o['worse_2mcse']} / {o['better_2mcse']} of {len(envs)} | {o['informative']} | {o['worse_informative']} / {o['better_informative']} | "
                            f"{100 * o['largest_diff']:+.1f} ({o['largest_diff_env']}); smallest {100 * o['smallest_diff']:+.1f} ({o['smallest_diff_env']}) |")
                    else:
                        log(f"| {k} v {k} | {n} | {conv} | {f3(o['naive_median'])} | n/a | n/a | {f3(o['naive_mean'])} | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
        log(f"\n### {lay}: exact ties between the two search-time scores, and both winners with zero variance (Welch test undefined; rev8_common calls it significant iff the scores differ)")
        for n in NS:
            for k in KS:
                cell = L["cells"][f"{k}|{n}"]
                log(f"   {k} v {k}, n = {n}: largest tie share {100 * cell['tie_naive_max']:.1f}%; environments with ties above 5%: {cell['envs_tie_naive_above_5pct']}"
                    + (f"; zero standard error of the gap: median {100 * cell['zero_se_naive_median']:.2f}%, max {100 * cell['zero_se_naive_max']:.1f}%" if n > 1 else ""))
        # per-environment table for the reference cell
        for (k, n) in ((16, 3), (8, 3), (4, 3)):
            cell = L["cells"][f"{k}|{n}"]
            log(f"\n### {lay}: per environment, both best of {k} on {n} seeds, % of comparisons (ordered by the true gap, smallest first)")
            log("| Environment | abs. mean true gap, top-quarter seed SDs | search-time: wrong / tied | fresh: wrong / tied | search-time, ties as half | fresh, ties as half | half: difference (MCSE) | strict: difference | ranked: search-time / fresh |")
            log("|---|---|---|---|---|---|---|---|---|")
            for e in sorted(envs, key=lambda e: cell["per_env"][e]["abs_true_gap_top"]):
                p = cell["per_env"][e]; a = p["naive"]; b = p["fresh"]
                if b is None:
                    log(f"| {e} | {p['abs_true_gap_top']:.2f} | {100 * a['strict'][0]:.1f} / {100 * a['tie'][0]:.1f} | n/a | {100 * a['half'][0]:.1f} | n/a | n/a | n/a | {100 * a['ranked'][0]:.1f} / n/a |")
                else:
                    log(f"| {e} | {p['abs_true_gap_top']:.2f} | {100 * a['strict'][0]:.1f} / {100 * a['tie'][0]:.1f} | {100 * b['strict'][0]:.1f} / {100 * b['tie'][0]:.1f} | {100 * a['half'][0]:.1f} | {100 * b['half'][0]:.1f} | "
                        f"{100 * (a['half'][0] - b['half'][0]):+.1f} ({100 * np.hypot(a['half'][1], b['half'][1]):.2f}) | {100 * (a['strict'][0] - b['strict'][0]):+.1f} | {100 * a['ranked'][0]:.1f} / {100 * b['ranked'][0]:.1f} |")

        # ranges over the six small-search cells (k in 4, 8, 16; n in 3, 5)
        sl = [f"{k}|{n}" for n in (3, 5) for k in KS]; rng = {}
        for conv in ("half", "strict", "ranked"):
            vals = {c: L["cells"][c][conv]["naive_median"][0] for c in sl}; r = {"naive_median": [min(vals.values()), max(vals.values())], "naive_median_argmin": min(vals, key=vals.get), "naive_median_argmax": max(vals, key=vals.get)}
            fr = {c: L["cells"][c][conv]["fresh_median"][0] for c in sl if L["cells"][c]["has_fresh"]}
            if fr: r.update({"fresh_median": [min(fr.values()), max(fr.values())], "fresh_cells": sorted(fr),
                             "worse_gt3": [L["cells"][c][conv]["worse_gt3"] for c in sorted(fr)], "better_gt3": [L["cells"][c][conv]["better_gt3"] for c in sorted(fr)],
                             "worse_2mcse": [L["cells"][c][conv]["worse_2mcse"] for c in sorted(fr)], "better_2mcse": [L["cells"][c][conv]["better_2mcse"] for c in sorted(fr)]})
            rng[conv] = r
            log(f"\n{lay}, six small-search cells, {conv}: search-time median over environments {100 * r['naive_median'][0]:.1f} (cell k|n = {r['naive_median_argmin']}) to {100 * r['naive_median'][1]:.1f} ({r['naive_median_argmax']})"
                + (f"; fresh {100 * r['fresh_median'][0]:.1f} to {100 * r['fresh_median'][1]:.1f}; cells with fresh seeds {r['fresh_cells']}: worse by > 3 points {r['worse_gt3']}, better by > 3 points {r['better_gt3']}; worse by > 2 MCSE {r['worse_2mcse']}, better {r['better_2mcse']}" if fr else "; no fresh seeds in these cells"))
        L["small_search_ranges"] = rng

        # unequal searches, 16 against 4: reported ahead but truly behind, with and without charging ties
        un = {}
        for n in NS:
            sc = [(e, o) for e in envs for o in ("AB", "BA")]
            def col(src, name): return np.array([src["pairs"][e]["cells"][f"{o}|16|4|{n}"].get(name, [float("nan")])[0] for e, o in sc])
            un[str(n)] = {"scenarios": len(sc), "falsewin_naive_half": float(np.nanmean(col(P, "falsewin_naive"))), "falsewin_fresh_half": float(np.nanmean(col(P, "falsewin_fresh"))),
                          "falsewin_naive_strict": float(np.nanmean(col(T, "falsewin_naive"))), "falsewin_fresh_strict": float(np.nanmean(col(T, "falsewin_fresh"))),
                          "tie_naive_mean": float(np.nanmean(col(T, "tie_naive"))), "tie_fresh_mean": float(np.nanmean(col(T, "tie_fresh"))),
                          "ahead_naive_strict": float(np.nanmean(col(T, "ahead_naive"))), "win_naive_half": float(np.nanmean(col(P, "win_naive"))), "win_true_half": float(np.nanmean(col(P, "win_true")))}
            u = un[str(n)]
            log(f"{lay}, 16 against 4, n = {n}, mean over {u['scenarios']} scenarios, %: favoured reported ahead but truly behind, ties as half: search-time {100 * u['falsewin_naive_half']:.1f}, fresh {100 * u['falsewin_fresh_half']:.1f}; "
                f"ties not charged (share of all comparisons): search-time {100 * u['falsewin_naive_strict']:.1f}, fresh {100 * u['falsewin_fresh_strict']:.1f}; tied reported scores: search-time {100 * u['tie_naive_mean']:.1f}, fresh {100 * u['tie_fresh_mean']:.1f}; "
                f"favoured reported ahead (half) {100 * u['win_naive_half']:.1f}, strictly ahead {100 * u['ahead_naive_strict']:.1f}; truly ahead {100 * u['win_true_half']:.1f}")
        L["unequal_16v4"] = un

    json.dump(res, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".log", "w").write("\n".join(_lines) + "\n")


if __name__ == "__main__":
    main()
