"""The search comparisons on scores that are not compressed near the top.

Run from the project root:  python -I -B pilots/rev5_regret.py
Writes pilots/out/rev5_regret.json and pilots/out/rev5_regret.log.

Loaders, seed splits, strategies and tie rules are those of rev5_truth_noise.py (imported from it), which in turn
imports arl_v2.load (RL-1) and arl_shrink_v2.load_rl2 + rl2_files.rl2_files (RL-2): floor = Q1 - 3*IQR of the
landscape's finite values, missing runs set to the floor, values below it clipped to it.

Truth.  RL-1: mean final return of the 5 held-out seeds perm[5:] (the original truth). For the one-seed strategies
(RS1, SH3) a second set of rows uses all 9 seeds not used for selection, perm[1:].
        RL-2: mean of the 25 held-out seeds.
Per repetition, with t = truth of every configuration, c = the configuration a strategy chose:
  (i)   regret in seed-SD units   (max(t) - t[c]) / sd_top
        sd_top is ONE constant per landscape: the square root of the mean within-configuration variance (ddof 1) of
        final returns over the top quarter of configurations (C // 4, ranked by the mean over ALL seeds), computed
        from all seeds (10 on RL-1, 50 on RL-2). It is a unit only; it is the same for every strategy, so it cannot
        favour one. Using all seeds means the top quarter is chosen and measured on the same seeds.
  (ii)  share of headroom          (t[c] - median(t)) / (max(t) - median(t))
        1 = the best configuration, 0 = the median configuration, negative = worse than the median. Not clipped.
  (iii) percentile rank            (rank of t[c] among t - 1) / (C - 1), as in the original analysis.
Comparisons are paired within a repetition and always oriented so that POSITIVE = BETTER THAN ONE-SEED RANDOM
SEARCH at the same budget: (i) regret(RS1) - regret(strategy) = (t[c_strategy] - t[c_RS1]) / sd_top (the best
configuration cancels, so noise in max(t) does not enter the difference, only the level); (ii) and (iii) strategy
minus RS1.

Degenerate denominators, decided from the denominators alone (all-seed configuration means and variances), before
any comparison was looked at:
  zero_var_top      at least 10% of the top-quarter configurations have zero seed variance (ties at a floor or a
                    ceiling), so sd_top is diluted and regret in seed-SD units is inflated;
  small_headroom    best minus median configuration (all-seed means) is under one sd_top ("below one
                    seed SD" rule, applied to the headroom);
  median_at_floor   the median configuration sits at the landscape's lowest value, so "median" in (ii) is the floor
                    and the share of headroom is the share of the floor-to-best range.
Every summary is given for all landscapes and for the landscapes with none of the three flags ("clean"). For RL-1 a
third set also drops landscapes in which the loader clipped 10% or more of all values (raw-unit results there depend
on the floor).

Summaries across landscapes: mean, median, number of landscapes with a positive difference, 95% percentile-bootstrap
intervals resampling environments (4000 resamples), Monte Carlo standard errors as in rev5_truth_noise.py.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import sys, os
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import json, time
import numpy as np
from scipy.stats import rankdata
from rev5_truth_noise import (rl1_landscapes, rl2_landscapes, rl1_chunk, rl2_chunk, Boot, summarise, mse, fm,
                              BUDGETS1, BUDGETS2, NS2, CHUNK, NBOOT)

SEED = 5052
R_RL1, R_RL2 = 20000, 20000
OUT = os.path.join(ROOT, "pilots", "out")
UNITS = ("sd", "head", "rank")
UNIT_NAME = {"sd": "seed-SD units   ", "head": "share of headroom", "rank": "percentile rank "}


def denominators(Yf):
    """Yf (C, S): final returns on all seeds. The seed-SD unit and the three flags."""
    C = Yf.shape[0]; m = Yf.mean(1); v = Yf.var(1, ddof=1); lo = Yf.min()
    top = np.argsort(-m, kind="stable")[: C // 4]
    sd_top = float(np.sqrt(v[top].mean())); best, med = float(m.max()), float(np.median(m))
    d = {"sd_top": sd_top, "sd_all_configs": float(np.sqrt(v.mean())), "best_minus_median": best - med,
         "headroom_in_sd_top": (best - med) / sd_top if sd_top > 0 else float("inf"),
         "zero_var_share_top": float((v[top] <= 1e-18 * max(1.0, best * best)).mean()),
         "share_configs_all_seeds_at_min": float(np.all(Yf <= lo, axis=1).mean()),
         "share_values_at_min": float((Yf <= lo).mean()),
         "median_position_in_min_to_best": (med - lo) / (best - lo)}
    d["flags"] = [k for k, on in (("zero_var_top", d["zero_var_share_top"] >= 0.10 or sd_top <= 1e-9 * (best - lo)),
                                  ("small_headroom", d["headroom_in_sd_top"] < 1.0),
                                  ("median_at_floor", d["median_position_in_min_to_best"] < 1e-9)) if on]
    return d


def run(collection, log):
    per = {}
    gen = rl1_landscapes() if collection == "rl1" else rl2_landscapes()
    for li, item in enumerate(gen):
        if collection == "rl1":
            name, env, Y, clip = item; Yf = Y[:, :, -1]
        else:
            (name, env, Y), clip = item, None; Yf = Y
        C = Yf.shape[0]; den = denominators(Yf); sd_top = den["sd_top"]
        rng = np.random.default_rng([SEED, 1 if collection == "rl1" else 2, li]); acc = {}; den_min = np.inf; den_bad = 0
        R = R_RL1 if collection == "rl1" else R_RL2
        for _ in range(R // CHUNK):
            rows = np.arange(CHUNK)
            if collection == "rl1":
                perm, picks = rl1_chunk(Y, rng, CHUNK)
                truths = {"t5": Yf.T[perm[:, 5:]].mean(1), "t9": Yf.T[perm[:, 1:]].mean(1)}
            else:
                H, picks = rl2_chunk(Y, rng, CHUNK)
                truths = {"t25": Yf.T[H].mean(1)}
            for tk, truth in truths.items():
                pr = (rankdata(truth, axis=1) - 1) / (C - 1); best = truth.max(1); med = np.median(truth, axis=1); d = best - med
                den_min = min(den_min, float(d.min())); den_bad += int((d <= 0).sum())
                ok = d > 0; dsafe = np.where(ok, d, 1.0)
                for key, p in picks.items():
                    if tk == "t9" and key[1] not in ("RS1", "SH3"):
                        continue                                    # only one-seed strategies leave nine unused seeds
                    t = truth[rows, p]
                    a = acc.setdefault((tk,) + key, {u: [] for u in UNITS})
                    a["sd"].append((best - t) / sd_top); a["head"].append(np.where(ok, (t - med) / dsafe, np.nan)); a["rank"].append(pr[rows, p])
        acc = {k: {u: np.concatenate(x) for u, x in v.items()} for k, v in acc.items()}
        o = {"env": env, "clip_frac": None if clip is None else float(clip), "n_cfg": int(C), **den,
             "min_headroom_over_reps_in_sd_top": den_min / sd_top, "reps_with_nonpositive_headroom": den_bad}
        for (tk, B, s), a in acc.items():
            base_key = "RS1" if collection == "rl1" else 1
            lab = f"{tk}|B{B}|{s if collection == 'rl1' else 'n%d' % s}"
            for u in UNITS:
                o[f"level|{u}|{lab}"] = mse(a[u])
            if s != base_key:
                b = acc[(tk, B, base_key)]
                o[f"diff|sd|{lab}"] = mse(b["sd"] - a["sd"])            # = (t_strategy - t_RS1) / sd_top
                o[f"diff|head|{lab}"] = mse(a["head"] - b["head"])
                o[f"diff|rank|{lab}"] = mse(a["rank"] - b["rank"])
        per[name] = o; log(f"  {collection} {name} done" + (f"   flags: {', '.join(den['flags'])}" if den["flags"] else ""))
    return per


def summaries(per, sets, mc, seed):
    S = {}
    for sname, names in sets.items():
        boot = Boot([per[n]["env"] for n in names], seed=seed)
        S[sname] = {"n_landscapes": len(names), "n_environments": boot.E}
        for key in per[names[0]]:
            if key.startswith(("diff|", "level|")):
                S[sname][key] = summarise(np.array([per[n][key][0] for n in names]), np.array([per[n][key][1] for n in names]), boot, mc)
    return S


def verdict(s_rank, s_unit):
    """how a unit's reading of a comparison differs from the percentile-rank reading"""
    def state(s):
        m, lo, hi = s["mean"]
        return "+" if lo > 0 else "-" if hi < 0 else "0"
    a, b = state(s_rank), state(s_unit); out = []
    if np.sign(s_rank["mean"][0]) != np.sign(s_unit["mean"][0]):
        out.append("mean changes sign")
    if a == "0" and b != "0":
        out.append("becomes clearly non-zero (%s)" % ("positive" if b == "+" else "negative"))
    if a != "0" and b == "0":
        out.append("interval now includes zero")
    if a != "0" and b != "0" and a != b:
        out.append("clear sign reversal")
    return "; ".join(out)


def report(log, title, per, S, cells, setnames):
    log(f"\n{title}")
    for lab, desc in cells:
        log(f"  {desc}")
        for u in UNITS:
            for sn in setnames:
                s = S[sn][f"diff|{u}|{lab}"]; v = "" if u == "rank" else verdict(S[sn][f"diff|rank|{lab}"], s)
                log(f"      {UNIT_NAME[u]} {sn:14s} n={s['n']:2d}  mean {fm(s)}  median {fm(s, 'median')}  positive {s['n_pos']:2d}/{s['n']}  MC se {s['mc_se_mean']:.4f}" + (f"   <-- vs rank: {v}" if v else ""))


if __name__ == "__main__":
    t0 = time.time(); logf = open(os.path.join(OUT, "rev5_regret.log"), "w")

    def log(s=""):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    log(f"rev5_regret.py  seed {SEED}  repetitions per landscape: RL-1 {R_RL1}, RL-2 {R_RL2}  bootstrap resamples {NBOOT}")
    per1 = run("rl1", log); log(f"RL-1 finished at {time.time() - t0:.0f} s")
    per2 = run("rl2", log); log(f"RL-2 finished at {time.time() - t0:.0f} s")
    mc = np.random.default_rng([SEED, 9])
    sets1 = {"all": list(per1), "clean": [n for n in per1 if not per1[n]["flags"]],
             "clean_lowclip": [n for n in per1 if not per1[n]["flags"] and per1[n]["clip_frac"] < 0.10]}
    sets2 = {"all": list(per2), "clean": [n for n in per2 if not per2[n]["flags"]]}
    S1 = summaries(per1, sets1, mc, SEED + 1); S2 = summaries(per2, sets2, mc, SEED + 2)

    log("\nDenominators per landscape (computed from all seeds; flags decided from these columns only)")
    for coll, per in (("RL-1", per1), ("RL-2", per2)):
        for n, o in per.items():
            log(f"  {coll} {n:36s} sd_top {o['sd_top']:10.4g}  best-median {o['best_minus_median']:10.4g} = {o['headroom_in_sd_top']:6.2f} sd_top  zero-variance share of top quarter {o['zero_var_share_top']:.2f}  configurations at the minimum on every seed {o['share_configs_all_seeds_at_min']:.2f}  "
                + (f"clipped {o['clip_frac']:.3f}  " if o["clip_frac"] is not None else f"values at minimum {o['share_values_at_min']:.3f}  ")
                + f"smallest per-repetition headroom {o['min_headroom_over_reps_in_sd_top']:.2f} sd_top" + (f"   FLAGS: {', '.join(o['flags'])}" if o["flags"] else ""))
    for coll, per, sets in (("RL-1", per1, sets1), ("RL-2", per2, sets2)):
        fl = {n: per[n]["flags"] for n in per if per[n]["flags"]}
        log(f"  {coll}: {len(fl)} of {len(per)} landscapes flagged: " + "; ".join(f"{n} ({', '.join(f)})" for n, f in fl.items()))
        if coll == "RL-1":
            log(f"  RL-1 clean landscapes with 10% or more of values clipped (dropped in 'clean_lowclip'): " + ", ".join(n for n in sets["clean"] if n not in sets["clean_lowclip"]))

    log("\nLevels for one-seed random search (mean over landscapes [interval]; median): regret in seed-SD units, share of headroom, percentile rank")
    for coll, S, budgets, lab, sn_list in (("RL-1, truth 5", S1, BUDGETS1, "t5|B%d|RS1", ("all", "clean")), ("RL-1, truth 9", S1, BUDGETS1, "t9|B%d|RS1", ("all", "clean")), ("RL-2, truth 25", S2, BUDGETS2, "t25|B%d|n1", ("all", "clean"))):
        for B in budgets:
            for sn in sn_list:
                a, b, c = (S[sn][f"level|{u}|{lab % B}"] for u in UNITS)
                log(f"  {coll} budget {B:3d} {sn:6s}: regret {a['mean'][0]:.3f} [{a['mean'][1]:.3f}, {a['mean'][2]:.3f}] (median {a['median'][0]:.3f})   headroom share {b['mean'][0]:.3f} [{b['mean'][1]:.3f}, {b['mean'][2]:.3f}] (median {b['median'][0]:.3f})   rank {c['mean'][0]:.3f} (median {c['median'][0]:.3f})")

    hdr = "difference from one-seed random search at the same budget, positive = better than one seed; mean [95% interval, environments resampled], median [interval], landscapes positive"
    cells1 = [(f"t5|B{B}|RS{n}", f"budget {B}: {n} seeds x {B // n} configurations minus 1 seed x {B}") for B in BUDGETS1 for n in (2, 3, 5)]
    report(log, f"RL-1 seeds per configuration (truth = 5 held-out seeds); {hdr}", per1, S1, cells1, ("all", "clean", "clean_lowclip"))
    cells1s = [(f"t5|B{B}|SH3", f"budget {B}: successive halving minus one-seed random search, truth 5") for B in BUDGETS1]
    report(log, f"RL-1 successive halving (truth = 5 held-out seeds); {hdr}", per1, S1, cells1s, ("all", "clean", "clean_lowclip"))
    cells1s9 = [(f"t9|B{B}|SH3", f"budget {B}: successive halving minus one-seed random search, truth 9") for B in BUDGETS1]
    report(log, f"RL-1 successive halving (truth = all 9 seeds not used for selection); {hdr}", per1, S1, cells1s9, ("all", "clean", "clean_lowclip"))
    cells2 = [(f"t25|B{B}|n{n}", f"budget {B}: {n} seeds x {B // n} configurations minus 1 seed x {B}" + ("   (one configuration: a random pick)" if B // n == 1 else "")) for B in BUDGETS2 for n in NS2[1:] if B // n >= 1]
    report(log, f"RL-2 seeds per configuration (truth = 25 held-out seeds); {hdr}", per2, S2, cells2, ("all", "clean"))

    log("\nCells where a unit reads differently from percentile rank (same landscape set):")
    V = []
    for coll, S, cells, sns in (("RL-1", S1, cells1 + cells1s + cells1s9, ("all", "clean", "clean_lowclip")), ("RL-2", S2, cells2, ("all", "clean"))):
        for lab, desc in cells:
            for sn in sns:
                for u in ("sd", "head"):
                    v = verdict(S[sn][f"diff|rank|{lab}"], S[sn][f"diff|{u}|{lab}"])
                    if v:
                        V.append({"collection": coll, "cell": lab, "set": sn, "unit": u, "verdict": v, "rank": S[sn][f"diff|rank|{lab}"]["mean"], "unit_value": S[sn][f"diff|{u}|{lab}"]["mean"]})
                        log(f"  {coll} {lab:14s} {sn:14s} {UNIT_NAME[u]}: {v}   rank {fm(S[sn][f'diff|rank|{lab}'])}   this unit {fm(S[sn][f'diff|{u}|{lab}'])}")
    if not V:
        log("  none")

    json.dump({"meta": {"seed": SEED, "R_rl1": R_RL1, "R_rl2": R_RL2, "n_boot": NBOOT, "seconds": time.time() - t0, "numpy": np.__version__,
                        "sets": {"rl1": sets1, "rl2": sets2}},
               "summary": {"rl1": S1, "rl2": S2}, "verdicts": V, "per_landscape": {"rl1": per1, "rl2": per2}}, open(os.path.join(OUT, "rev5_regret.json"), "w"), indent=1)
    log(f"\ndone in {time.time() - t0:.0f} s")
