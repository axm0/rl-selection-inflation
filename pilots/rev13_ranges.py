"""The environment-resampling ranges of Tables 2 and 5 (inflation; coverage) with enough resamples for their printed digits.

    python -I -B pilots/rev13_ranges.py        -> pilots/out/rev13_ranges.{json,log}     (about a minute; no data needed)

The ranges were first computed by rev6_common.cboot with 4,000 resamples. Repeating the simulations
with other random numbers showed that the ends of those ranges changed by up to several units of their second decimal
between repeats, also where the per-landscape values were identical: the resampled medians take few distinct values,
and a 2.5th percentile estimated from 4,000 of them jumps between neighbouring values. Here the same bootstrap (whole
environments resampled with replacement, the median over the landscapes of the resampled environments, percentiles
2.5 and 97.5 by linear interpolation) is run with B = 200,000 resamples and three seeds, from the saved per-landscape
values:

  Table 3   measured inflation in pooled seed SDs: ARLBench from rev7_inflation_rl12.json, Risk-Aware ARLBench from
            rev13_precise.json; eight search sizes
  Table 6   paired difference of coverage, with minus without selection, from rev6_reporting.json; six search sizes

Risk-Aware ARLBench has ten environments, so its bootstrap distribution is also enumerated exactly (92,378 ways of
drawing ten environments with replacement); the exact 2.5% and 97.5% points are the ones to print for it. For ARLBench
(21 environments) the value of seed 1 is the one to print; the log gives all three seeds and the largest difference
between them. Where an end sits at a jump of the resampled median, the seeds can still disagree.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json
import numpy as np

OUT = "pilots/out/rev13_ranges"; B = 200000; SEEDS = (1, 2, 3); CHUNK = 20000
T3 = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 1), (16, 3), (16, 5), (64, 3)]; SIX = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]


def boot_median(values, envs, seed):
    """Percentile bootstrap of the median over landscapes with whole environments resampled: (point, lo, hi)."""
    v = np.asarray(values, float); uniq = sorted(set(envs)); e = np.array([uniq.index(x) for x in envs]); order = np.argsort(v, kind="stable"); vs = v[order]; es = e[order]
    rng = np.random.default_rng([1360, seed]); bs = []
    for _ in range(B // CHUNK):
        cnt = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=CHUNK)        # how often each environment is drawn
        w = cnt[:, es]; cs = np.cumsum(w, 1); n = cs[:, -1]                                     # weights of the landscapes in value order
        lo = (cs > ((n - 1) // 2)[:, None]).argmax(1); hi = (cs > (n // 2)[:, None]).argmax(1)   # the two middle order statistics
        bs.append((vs[lo] + vs[hi]) / 2)
    bs = np.concatenate(bs)
    return float(np.median(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def exact_median(values, envs):
    """The same bootstrap without resampling error, for few environments: every way of drawing the environments with
    replacement is enumerated with its multinomial probability, and the 2.5% and 97.5% points are those of the exact
    distribution of the resampled median (the smallest value whose cumulative probability reaches the level)."""
    from math import factorial
    from itertools import combinations
    v = np.asarray(values, float); uniq = sorted(set(envs)); E = len(uniq); e = np.array([uniq.index(x) for x in envs]); order = np.argsort(v, kind="stable"); vs = v[order]; es = e[order]
    comps = np.array([np.diff(np.array((-1,) + c + (2 * E - 1,))) - 1 for c in combinations(range(2 * E - 1), E - 1)])        # all count vectors that sum to E (stars and bars)
    lf = np.array([np.log(float(factorial(i))) for i in range(E + 1)]); logp = lf[E] - lf[comps].sum(1) - E * np.log(E); p = np.exp(logp)
    w = comps[:, es]; cs = np.cumsum(w, 1); n = cs[:, -1]; lo = (cs > ((n - 1) // 2)[:, None]).argmax(1); hi = (cs > (n // 2)[:, None]).argmax(1); med = (vs[lo] + vs[hi]) / 2
    o = np.argsort(med, kind="stable"); cp = np.cumsum(p[o]); q = lambda level: float(med[o][np.searchsorted(cp, level - 1e-12)])
    return float(np.median(v)), q(0.025), q(0.975), float(cp[-1])


def main():
    log = open(OUT + ".log", "w"); say = lambda *a: (print(*a), log.write(" ".join(str(x) for x in a) + "\n"))
    say(f"rev13_ranges.py  numpy {np.__version__}; B = {B} resamples; seeds {SEEDS}")
    i7 = json.load(open("pilots/out/rev7_inflation_rl12.json"))["per_landscape"]["RL-1"]; p13 = json.load(open("pilots/out/rev13_precise.json"))["per_landscape"]; rp = json.load(open("pilots/out/rev6_reporting.json"))["per_landscape"]
    res = {}; worst = {"Table 3": 0.0, "Table 6": 0.0}
    for coll, L, field in (("RL-1", i7, "meas"), ("RL-2", p13, "measured")):
        for k, n in T3:
            key = f"k{k}_n{n}"; v = [r["cells"][key][field] for r in L]; env = [r["env"] for r in L]
            r3 = [boot_median(v, env, s) for s in SEEDS]; res[f"T3|{coll}|{key}"] = {"point": r3[0][0], "lo": [x[1] for x in r3], "hi": [x[2] for x in r3]}
            if coll == "RL-2": ex = exact_median(v, env); res[f"T3|{coll}|{key}"]["exact"] = [ex[1], ex[2]]; assert abs(ex[3] - 1) < 1e-9
            d = max(max(x[1] for x in r3) - min(x[1] for x in r3), max(x[2] for x in r3) - min(x[2] for x in r3)); worst["Table 3"] = max(worst["Table 3"], d)
            say(f"Table 3 {coll} best of {k} on {n}: {r3[0][0]:.4f}  lo " + " ".join(f"{x[1]:.4f}" for x in r3) + "  hi " + " ".join(f"{x[2]:.4f}" for x in r3))
            if coll == "RL-2": say(f"        exact: {ex[1]:.4f} {ex[2]:.4f}")
    for k, n in SIX:
        key = f"k{k}_n{n}"; v = [r["real"]["cells"][key]["c_sel"] - r["real"]["cells"][key]["c_unsel"] for r in rp]; env = [r["env"] for r in rp]
        r3 = [boot_median(v, env, s) for s in SEEDS]; res[f"T6|{key}"] = {"point": r3[0][0], "lo": [x[1] for x in r3], "hi": [x[2] for x in r3]}; ex = exact_median(v, env); res[f"T6|{key}"]["exact"] = [ex[1], ex[2]]
        d = max(max(x[1] for x in r3) - min(x[1] for x in r3), max(x[2] for x in r3) - min(x[2] for x in r3)); worst["Table 6"] = max(worst["Table 6"], d)
        say(f"Table 6 best of {k} on {n}: {r3[0][0]:+.4f}  lo " + " ".join(f"{x[1]:+.4f}" for x in r3) + "  hi " + " ".join(f"{x[2]:+.4f}" for x in r3)); say(f"        exact: {ex[1]:+.4f} {ex[2]:+.4f}")
    say(f"\nlargest difference of a range end between the three seeds: Table 3 {worst['Table 3']:.5f}; Table 6 {worst['Table 6']:.5f}")
    json.dump({"settings": {"B": B, "seeds": list(SEEDS), "seed_base": 1360}, "ranges": res, "largest_difference_between_seeds": worst}, open(OUT + ".json", "w"), indent=1); log.close()


if __name__ == "__main__":
    main()
