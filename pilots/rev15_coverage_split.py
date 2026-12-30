"""Coverage of the t-interval on fresh seeds, split by zero-error-bar landscapes and the rest (Table E1).

    python -I -B pilots/rev15_coverage_split.py      -> pilots/out/rev15_coverage_split.{json,log}   (a second; no data needed)

Section 4.2 attributes the shortfall of the interval's coverage to the shape of the seed distributions: winners that
sit at a return bound or mix floor values with occasional successes. This script tests that attribution on the saved
per-landscape values. No search is replayed.

  coverage   rev6_reporting.json, Risk-Aware ARLBench (19 landscapes): per landscape and search size the coverage of
             the nominal 95% Student-t interval on n fresh seeds of the winner ("without selection") and on its n
             selection seeds ("with selection"), against the 30-seed held-out mean;
  groups     rev13_precise.json: a landscape is a zero-error-bar landscape at a search size when the winner's own
             standard error is exactly zero in more than 5% of searches (the definition of Section 2 and Table 4);
  baseline   the same interval on normal data against a 30-seed mean: 2 F_t(t_crit / sqrt(1 + n / 30)) - 1.

Per search size: the number of landscapes in each group, and the median, lowest and highest coverage in each group.
As a check that needs none of these two files, the same split is made from the separate recomputation
(v10_own_recompute_A_s1.json for the groups, v10_own_recompute_B_s1.json for the coverage), if those files are present.
"""
import json, math, os, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(os.path.dirname(HERE)); OUT = "pilots/out/rev15_coverage_split"
SIX = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]


def main():
    log = open(OUT + ".log", "w"); say = lambda *a: (print(*a), log.write(" ".join(str(x) for x in a) + "\n"))
    rp = json.load(open("pilots/out/rev6_reporting.json"))["per_landscape"]; p13 = {r["name"]: r for r in json.load(open("pilots/out/rev13_precise.json"))["per_landscape"]}
    own = os.path.exists("pilots/out/v10_own_recompute_A_s1.json") and os.path.exists("pilots/out/v10_own_recompute_B_s1.json")
    if own: A = json.load(open("pilots/out/v10_own_recompute_A_s1.json"))["landscapes"]; B = json.load(open("pilots/out/v10_own_recompute_B_s1.json"))["landscapes"]
    base = {n: float(2 * stats.t.cdf(stats.t.ppf(0.975, n - 1) / math.sqrt(1 + n / 30), n - 1) - 1) for n in (3, 5)}; res = {"normal_baseline": {str(n): base[n] for n in base}, "cells": {}}
    say("rev15_coverage_split.py: coverage without selection (interval on n fresh seeds), Risk-Aware ARLBench; zero-error-bar landscapes against the rest")
    say("search size | zero-error-bar: landscapes, median [lowest, highest] | rest: landscapes, median [lowest, highest] | rest below the normal baseline by, points | separate recomputation: medians")
    for k, n in SIX:
        key = f"k{k}_n{n}"; names = [r["name"] for r in rp]; fl = np.array([p13[x]["cells"][key]["zero_share"] > 0.05 for x in names])
        cu = np.array([r["real"]["cells"][key]["c_unsel"] for r in rp]); cs = np.array([r["real"]["cells"][key]["c_sel"] for r in rp])
        g = lambda v, m: {"landscapes": int(m.sum()), "median": float(np.median(v[m])), "lowest": float(v[m].min()), "highest": float(v[m].max())}
        d = {"zero_error_bar": g(cu, fl), "rest": g(cu, ~fl), "zero_error_bar_with_selection": g(cs, fl), "rest_with_selection": g(cs, ~fl), "zero_error_bar_names": [x for x, f in zip(names, fl) if f],
             "rest_shortfall_points": float(100 * (base[n] - np.median(cu[~fl]))), "zero_error_bar_shortfall_points": float(100 * (base[n] - np.median(cu[fl]))), "rest_below_0.90": int((cu[~fl] < 0.90).sum())}
        line = f"best of {k:2d} on {n} | {d['zero_error_bar']['landscapes']}, {d['zero_error_bar']['median']:.3f} [{d['zero_error_bar']['lowest']:.3f}, {d['zero_error_bar']['highest']:.3f}] | {d['rest']['landscapes']}, {d['rest']['median']:.3f} [{d['rest']['lowest']:.3f}, {d['rest']['highest']:.3f}] | {d['rest_shortfall_points']:.1f}"
        if own:
            flo = np.array([A[x]["cells"][key]["zero_se_share"] > 0.05 for x in names]); cuo = np.array([B[x]["cells"][key]["cover_without"] for x in names])
            d["separate_recomputation"] = {"same_groups": bool((fl == flo).all()), "zero_error_bar_median": float(np.median(cuo[flo])), "rest_median": float(np.median(cuo[~flo]))}; line += f" | same groups: {d['separate_recomputation']['same_groups']}; {np.median(cuo[flo]):.3f}, {np.median(cuo[~flo]):.3f}"
        res["cells"][key] = d; say(line)
    z = [res["cells"][f"k{k}_n{n}"] for k, n in SIX]
    say(f"medians over the six search sizes: zero-error-bar {min(x['zero_error_bar']['median'] for x in z):.3f} to {max(x['zero_error_bar']['median'] for x in z):.3f}; rest {min(x['rest']['median'] for x in z):.3f} to {max(x['rest']['median'] for x in z):.3f}; "
        f"the rest is below the normal baseline ({base[3]:.3f} on 3 seeds, {base[5]:.3f} on 5) by {min(x['rest_shortfall_points'] for x in z):.1f} to {max(x['rest_shortfall_points'] for x in z):.1f} points, the zero-error-bar landscapes by {min(x['zero_error_bar_shortfall_points'] for x in z):.1f} to {max(x['zero_error_bar_shortfall_points'] for x in z):.1f}")
    json.dump(res, open(OUT + ".json", "w"), indent=1); log.close()


if __name__ == "__main__":
    main()
