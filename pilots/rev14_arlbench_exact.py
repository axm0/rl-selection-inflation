"""The ARLBench "measured" column of Table 2, and the bands of Figures 1 and S2, without Monte Carlo error.

    python -I -B pilots/rev14_arlbench_exact.py      -> pilots/out/rev14_arlbench_exact.{json,log}   (about a minute)

ARLBench has 10 seeds, so every subset of n selection seeds is used and the draw of the k configurations is integrated
out. Two random elements remained in the values printed before: exact ties between search-time scores were broken by
random keys (6 replicates in rev7_inflation.py), and the environment-resampling range came from random resamples
(rev13_ranges.py). At best of 16 on 1 seed, where ties are common, the lower end of the range printed as 0.60, 0.61
or 0.62 depending on the tie keys. Here neither is random:

  ties      each member of a group of tied scores gets the mean of the probabilities, of being the best of a random
            k-subset, that belong to the ranks the group occupies: the expectation over uniformly random tie-breaks;
  range     the distribution of the resampled median is computed exactly (v12_own.env_boot_exact), which is possible
            because the median depends on a resample only through counts of landscapes below a value.

Own reading of the raw files (v12_own.py), no code shared with rev7_inflation.py. The log compares each value with
the saved rev7_inflation_rl12.json (random tie keys) and, for Risk-Aware ARLBench, the exact range computed here with
the enumeration of rev13_ranges.json from the per-landscape values of rev13_precise.json.

Figures 1 and S2 draw the median and its range for 4, 8, 16 and 64 configurations on 1 to 5 seeds, on both datasets.
All twenty search sizes are therefore computed here: ARLBench as above, Risk-Aware ARLBench from the per-landscape
values of rev13_precise.json (300,000 random seed subsets per landscape; 1, 3 and 5 seeds) or, at 2 and 4 seeds, of
rev7_inflation_rl12.json (30,000 subsets), with the exact range.
"""
import itertools, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v12_own as o

os.chdir(o.ROOT); OUT = "pilots/out/rev14_arlbench_exact"; T3 = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 1), (16, 3), (16, 5), (64, 3)]
ALL = [(k, n) for k in (4, 8, 16, 64) for n in (1, 2, 3, 4, 5)]


def main():
    t0 = time.time(); log = open(OUT + ".log", "w"); say = lambda *a: (print(*a), log.write(" ".join(str(x) for x in a) + "\n"))
    say(f"rev14_arlbench_exact.py  numpy {np.__version__}; ties averaged exactly; ranges from the exact distribution of the resampled median")
    L = o.load_arlbench(); names = sorted(L); envs = [L[n][0] for n in names]; res = {"per_landscape": {}, "cells": {}, "risk_aware_ranges": {}}
    for name in names:
        Y = L[name][2]; C, S = Y.shape; tol = 1e-9 * np.ptp(Y); sd = o.pooled_sd(Y); tot = Y.sum(1); row = {"env": L[name][0], "pooled_sd": sd}
        for k, n in ALL:
            w = o.rank_weights(C, k); acc = 0.0; cnt = 0
            for A in itertools.combinations(range(S), n):
                x = Y[:, A].mean(1); t = (tot - Y[:, A].sum(1)) / (S - n); pw = o.tie_weights(x, w, tol); acc += float((pw * (x - t)).sum()); cnt += 1
            row[f"k{k}_n{n}"] = acc / cnt / sd if sd > 0 else float("nan")
        res["per_landscape"][name] = row
    sv = {r["name"]: r for r in json.load(open("pilots/out/rev7_inflation_rl12.json"))["per_landscape"]["RL-1"]}
    say("\nTable 3, ARLBench, measured (pooled seed SDs): median over the 42 landscapes [exact 2.5% and 97.5% points, environments resampled]; saved run with random tie keys beside it")
    for k, n in T3 + [c for c in ALL if c not in T3]:
        if (k, n) == ALL[0] or (k, n) == [c for c in ALL if c not in T3][0]: say("  search sizes of Table 3:" if (k, n) in T3 else "  the other search sizes of Figures 1 and S2:")
        v = [res["per_landscape"][nm][f"k{k}_n{n}"] for nm in names]; (lo, hi), tot = o.env_boot_exact(v, envs)
        svv = [sv[nm]["cells"][f"k{k}_n{n}"]["meas"] for nm in names] if all(nm in sv for nm in names) else None
        d = {"median": float(np.median(v)), "lo": lo, "hi": hi, "total_probability": tot}
        if svv is not None:
            (slo, shi), _ = o.env_boot_exact(svv, envs); d.update(saved_median=float(np.median(svv)), saved_lo=slo, saved_hi=shi, largest_landscape_difference=float(np.max(np.abs(np.array(v) - np.array(svv)))))
        res["cells"][f"k{k}_n{n}"] = d
        say(f"  best of {k:2d} on {n}: {d['median']:.4f} [{lo:.4f}, {hi:.4f}]" + (f"   saved values: {d['saved_median']:.4f} [{d['saved_lo']:.4f}, {d['saved_hi']:.4f}]; largest difference of one landscape {d['largest_landscape_difference']:.4f}" if svv is not None else ""))
    p13 = json.load(open("pilots/out/rev13_precise.json"))["per_landscape"]; sv2 = json.load(open("pilots/out/rev7_inflation_rl12.json"))["per_landscape"]["RL-2"]; rr = json.load(open("pilots/out/rev13_ranges.json"))["ranges"]
    say("\nRisk-Aware ARLBench, the exact range computed here against the enumeration of rev13_ranges.json (same per-landscape values)")
    for k, n in T3 + [c for c in ALL if c not in T3]:
        key = f"k{k}_n{n}"; long_run = key in p13[0]["cells"]           # rev13_precise.py has 1, 3 and 5 seeds; 2 and 4 seeds come from the shorter run of rev7_inflation.py
        v = [r["cells"][key]["measured"] for r in p13] if long_run else [r["cells"][key]["meas"] for r in sv2]; (lo, hi), tot = o.env_boot_exact(v, [r["env"] for r in (p13 if long_run else sv2)])
        d = {"median": float(np.median(v)), "lo": lo, "hi": hi, "values_from": "rev13_precise.json" if long_run else "rev7_inflation_rl12.json"}
        if (k, n) in T3:
            ex = rr[f"T3|RL-2|k{k}_n{n}"]["exact"]; d.update(enumerated=ex, agree=bool(abs(lo - ex[0]) < 1e-12 and abs(hi - ex[1]) < 1e-12))
        res["risk_aware_ranges"][f"k{k}_n{n}"] = d
        say(f"  best of {k:2d} on {n}: {d['median']:.4f} [{lo:.4f}, {hi:.4f}]" + (f"  enumerated [{ex[0]:.4f}, {ex[1]:.4f}]  {'agree' if d['agree'] else 'DIFFER'}" if (k, n) in T3 else ""))
    json.dump(res, open(OUT + ".json", "w"), indent=1); say(f"\nwrote {OUT}.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    o.need_data(); main()
