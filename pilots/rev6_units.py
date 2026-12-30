"""The headline inflation in the units a practitioner has.

Run:  python -I -B pilots/rev6_units.py [workers, default 2]
Writes pilots/out/rev6_units.log and pilots/out/rev6_units.json.

Protocol of the original analysis: best of k configurations on n seeds; seeds split into
a selection half and a truth half (RL-1 5 / 5, all 252 splits and all n-subsets, repeated TREP times with fresh tie
keys; RL-2 25 / 25, R2 random splits); d = winner's mean on its n selection seeds - its mean on the truth half; the
draw of k configurations integrated out; ties uniformly at random, seeded. All configurations share seed indices.

Units, per landscape and (k, n):
  pooled SD   E[d] / sqrt(mean over ALL configurations of the variance over ALL seeds)          (draft, Table 3b)
  pooled SE   E[d] / (pooled SD / sqrt(n))                                                       (draft, Table 3c)
  (i)   the winner's own seed SD, estimated on the held-out (truth) seeds, which played no part in selection:
        E[d] / E[s_held]   (ratio of means; s_held = SD with n - 1 denominator of the winner's truth-half runs)
        also E[d] / sqrt(E[s_held^2]) and the mean over searches of d / s_held where s_held > 0.
  (ii)  the standard error the practitioner would compute from the winner's n selection seeds, se = s_sel / sqrt(n):
        E[d] / E[se]       (ratio of means: the average overstatement in average own error bars)
        and the distribution over searches of d / se (quartiles; share above 1, above 2, above the t critical value).
        Searches with se = 0 (all n selection seeds identical) have no finite ratio: d / se is counted as +inf, -inf
        or 0 according to the sign of d, and their share is reported.
Degenerate scale, fixed before the run: a landscape is flagged under (i) if s_held = 0 in more than 5% of searches,
under (ii) if se = 0 in more than 5% of searches (the shares at 1% and 25% are also given); under the pooled units
if the pooled seed SD is zero; under the gap unit by the original rule (rev5_units.py: gap below one pooled seed SD,
or more than half the configurations with their median run at the lowest value).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import itertools, json, math, sys
from multiprocessing import Pool
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev6_units"; KS = (4, 8, 16, 64); NS = (3, 5); TREP = 8; R2 = 6000; NB = 20; FLAG = 0.05


def one(args):
    coll, li, name, env, Y = args
    rng = np.random.default_rng([620, li, coll == "RL-2"]); C, S = Y.shape; nA = S // 2; tol = c6.TIE_REL * np.ptp(Y); sd = math.sqrt(Y.var(1, ddof=1).mean())
    m = Y.mean(1); gap = float(np.percentile(m, 95) - np.median(m)); lo = Y.min()
    res = {"name": name, "env": env, "pooled_sd": sd, "gap_over_sd": gap / sd if sd > 0 else float("nan"), "share_cfg_at_floor": float((np.median(Y, 1) <= lo + 1e-9 * max(np.ptp(Y), 1e-300)).mean()), "cells": {}}
    res["gap_degenerate_draft_rule"] = bool(res["gap_over_sd"] < 1.0 or res["share_cfg_at_floor"] > 0.5)
    for n in NS:
        if coll == "RL-1":
            cs = [(sel, B) for B in itertools.combinations(range(S), S - nA) for sel in itertools.combinations([x for x in range(S) if x not in B], n)]
            sel = np.tile(np.array([a for a, _ in cs]), (TREP, 1)); tru = np.tile(np.array([b for _, b in cs]), (TREP, 1))
        else:
            perm = np.argsort(rng.random((R2, S)), 1); sel, tru = perm[:, :n], perm[:, nA:]
        o, pc, hist = c6.inflation_kernel(Y, sel, tru, KS, rng, tol, hist_ks=KS)
        for k in KS:
            v = o[k]; E = {a: float(x.mean()) for a, x in v.items()}; h = hist[k]["r_se"]; hh = hist[k]["r_held"]
            nb = TREP if coll == "RL-1" else NB       # RL-1: the only randomness is the tie keys, so a batch is one full replicate of the enumeration
            bt = lambda a: np.array([x.mean() for x in np.array_split(v[a], nb)])
            mcse = lambda num, den: float((bt(num) / bt(den)).std(ddof=1) / math.sqrt(nb))
            cell = {"d_raw": E["d"], "pooled_sd": E["d"] / sd, "pooled_se": E["d"] * math.sqrt(n) / sd, "pooled_sd_mcse": float(bt("d").std(ddof=1) / math.sqrt(nb) / sd),
                    "i_ratio_of_means": E["d"] / E["s_held"] if E["s_held"] > 0 else float("nan"), "i_rms": E["d"] / math.sqrt(E["s_held2"]) if E["s_held2"] > 0 else float("nan"),
                    "i_mean_of_ratios": E["r_held"] / E["ok_held"] if E["ok_held"] > 0 else float("nan"), "i_zero_share": 1 - E["ok_held"], "i_mcse": mcse("d", "s_held") if E["s_held"] > 0 else float("nan"),
                    "i_scale_over_pooled_sd": E["s_held"] / sd, "i_median_of_ratios": c6.hist_quantiles(hh)[1],
                    "ii_ratio_of_means": E["d"] / E["se"] if E["se"] > 0 else float("nan"), "ii_mcse": mcse("d", "se") if E["se"] > 0 else float("nan"), "ii_zero_share": 1 - E["ok_se"], "ii_inf_share": E["inf_se"],
                    "ii_scale_over_pooled_se": E["se"] * math.sqrt(n) / sd, "ii_quartiles_over_searches": c6.hist_quantiles(h), "ii_share_above_1": c6.hist_tail(h, 1.0)[0], "ii_share_below_m1": c6.hist_tail(h, 1.0)[1],
                    "ii_share_above_2": c6.hist_tail(h, 2.0)[0], "ii_share_below_m2": c6.hist_tail(h, 2.0)[1],
                    "ii_share_above_tcrit": c6.hist_tail(h, c6.tcrit(n - 1))[0], "ii_share_below_mtcrit": c6.hist_tail(h, c6.tcrit(n - 1))[1], "ii_mean_of_finite_ratios": E["r_se"] / E["ok_se"] if E["ok_se"] > 0 else float("nan")}
            res["cells"][f"k{k}_n{n}"] = cell
    return coll, res


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    log = c6.Log(OUT + ".log"); log(f"rev6_units.py  numpy {np.__version__}; ties: uniformly random, seeded; RL-1 enumerated x {TREP} tie replicates; RL-2 {R2} random splits")
    jobs = [(coll, li, name, env, Y) for coll in ("RL-1", "RL-2") for li, (name, env, Y) in enumerate(c6.load(coll))]
    with Pool(workers) as pool: out = pool.map(one, jobs, chunksize=1)
    RES = {c: [r for cc, r in out if cc == c] for c in ("RL-1", "RL-2")}; SUM = {}
    r5p = "pilots/out/rev5_units.json"                      # an earlier computation, printed beside this one in the log; it is kept in pilots/out/not_cited/
    r5 = json.load(open(r5p if __import__("os").path.exists(r5p) else "pilots/out/not_cited/rev5_units.json"))["summary"]
    for coll in RES:
        L = RES[coll]; env = [r["env"] for r in L]; g = lambda key, a: np.array([r["cells"][key][a] for r in L], float)
        log(f"\n## B1. {coll} ({len(L)} landscapes): inflation of the winner's score, median over landscapes (quartiles) [95% interval of the median, environments resampled]\n")
        rows = []
        for k in KS:
            for n in NS:
                key = f"k{k}_n{n}"; row = [f"best of {k}", n]; S_ = {}
                for a in ("pooled_sd", "pooled_se", "i_ratio_of_means", "ii_ratio_of_means"):
                    v = g(key, a); ci = c6.cboot(v, env); S_[a] = {"median_q": c6.q3(v), "ci": ci, "n_finite": int(np.isfinite(v).sum())}
                    row.append(f"{c6.fq(v)} [{ci[1]:.2f}, {ci[2]:.2f}]" + (f" (n={int(np.isfinite(v).sum())})" if not np.isfinite(v).all() else ""))
                row.insert(3, f"{r5[coll][key]['sd']['median'][0]:.2f}"); row.insert(5, f"{r5[coll][key]['se']['median'][0]:.2f}")
                q = np.array([r["cells"][key]["ii_quartiles_over_searches"] for r in L]); S_["ii_median_over_searches"] = c6.q3(q[:, 1])
                row.append(f"{np.median(q[:, 1]):.2f} ({np.percentile(q[:, 1], 25):.2f} to {np.percentile(q[:, 1], 75):.2f})")
                row.append(f"{np.median(g(key, 'ii_share_above_1')):.2f} / {np.median(g(key, 'ii_share_above_2')):.2f} / {np.median(g(key, 'ii_share_below_m1')):.2f}")
                rows.append(row); SUM[f"{coll}|{key}"] = S_
        c6.md(log, ["Search", "Seeds", "pooled seed SD (here)", "draft 3b", "pooled SE (here)", "draft 3c", "(i) winner's own held-out seed SD", "(ii) own SE from the n selection seeds (ratio of means)",
                    "(ii) median search: d / own SE, median over landscapes (quartiles)", "(ii) share of searches with d / own SE > 1 / > 2 / < -1 (medians)"], rows)
        ok_i = [r["cells"][c]["i_mcse"] for r in L for c in r["cells"] if r["cells"][c]["i_zero_share"] <= FLAG]; ok_ii = [r["cells"][c]["ii_mcse"] for r in L for c in r["cells"] if r["cells"][c]["ii_zero_share"] <= FLAG]
        log(f"\nMonte Carlo s.e. of one landscape's value, median (max) over landscapes and cells: pooled SD {np.median([r['cells'][c]['pooled_sd_mcse'] for r in L for c in r['cells']]):.4f} ({np.max([r['cells'][c]['pooled_sd_mcse'] for r in L for c in r['cells']]):.4f}); "
            f"(i), landscapes not flagged in B3: {np.nanmedian(ok_i):.4f} ({np.nanmax(ok_i):.4f}); (ii), landscapes not flagged: {np.nanmedian(ok_ii):.4f} ({np.nanmax(ok_ii):.4f}). In flagged landscapes the ratio of means has a denominator near zero and is not a stable number."
            + (" RL-1: every seed case is enumerated; the error shown is that of the random tie keys (8 replicates)." if coll == "RL-1" else ""))
        log(f"\n## B2. {coll}: the scales themselves, and alternative forms (medians over landscapes; quartiles in brackets)\n")
        rows = []
        for k in KS:
            for n in NS:
                key = f"k{k}_n{n}"
                rows.append([f"best of {k}", n, c6.fq(g(key, "i_scale_over_pooled_sd")), c6.fq(g(key, "ii_scale_over_pooled_se")), c6.fq(g(key, "i_rms")), c6.fq(g(key, "i_mean_of_ratios")), c6.fq(g(key, "i_median_of_ratios")),
                             c6.fq(g(key, "ii_mean_of_finite_ratios")), f"{np.median(g(key, 'ii_share_above_tcrit')):.3f} / {np.median(g(key, 'ii_share_below_mtcrit')):.3f}"])
        c6.md(log, ["Search", "Seeds", "E[winner's held-out SD] / pooled SD", "E[own SE] / pooled SE", "(i) with root-mean-square SD", "(i) mean over searches of d / s_held (s_held > 0)", "(i) median over searches of d / s_held",
                    "(ii) mean over searches of d / own SE (se > 0; heavy-tailed)", "(ii) share of searches with the truth below / above the winner's own 95% t-interval"], rows)
        log(f"\n## B3. {coll}: landscapes with a degenerate scale under each unit\n")
        rows = []
        for k in KS:
            for n in NS:
                key = f"k{k}_n{n}"; zi = g(key, "i_zero_share"); zs = g(key, "ii_zero_share"); zf = g(key, "ii_inf_share")
                SUM[f"{coll}|{key}"]["degenerate"] = {"i": [r["name"] for r, z in zip(L, zi) if z > FLAG], "ii": [r["name"] for r, z in zip(L, zs) if z > FLAG]}
                rows.append([f"best of {k}", n, f"{(zi > 0.01).sum()} / {(zi > FLAG).sum()} / {(zi > 0.25).sum()}", f"{np.median(zi):.3f}, {zi.max():.2f}", f"{(zs > 0.01).sum()} / {(zs > FLAG).sum()} / {(zs > 0.25).sum()}", f"{np.median(zs):.3f}, {zs.max():.2f}",
                             f"{np.median(zf):.3f}, {zf.max():.2f}"])
        c6.md(log, ["Search", "Seeds", "(i): landscapes with s_held = 0 in > 1% / > 5% / > 25% of searches", "(i) zero share: median, max", "(ii): landscapes with own SE = 0 in > 1% / > 5% / > 25% of searches", "(ii) zero share: median, max",
                    "(ii) SE = 0 and score off (infinitely many error bars): median, max"], rows)
        ng = sum(r["gap_degenerate_draft_rule"] for r in L); SUM[f"{coll}|degenerate_gap_draft_rule"] = [r["name"] for r in L if r["gap_degenerate_draft_rule"]]
        log(f"\nPooled seed SD or SE: {sum(r['pooled_sd'] <= 0 for r in L)} of {len(L)} landscapes degenerate (zero pooled variance). Gap unit, the original rule: {ng} of {len(L)}.")
        for key in ("k8_n3", "k16_n3", "k16_n5"):
            log(f"   flagged at {key} (> 5% of searches): (i) " + (", ".join(f"{r['name']} {r['cells'][key]['i_zero_share']:.2f}" for r in L if r['cells'][key]['i_zero_share'] > FLAG) or "none")
                + "; (ii) " + (", ".join(f"{r['name']} {r['cells'][key]['ii_zero_share']:.2f}" for r in L if r['cells'][key]['ii_zero_share'] > FLAG) or "none"))
        log(f"\n## B4. {coll}: units (i) and (ii) with the flagged landscapes removed (median, quartiles, number kept)\n")
        rows = []
        for k in KS:
            for n in NS:
                key = f"k{k}_n{n}"; ki = g(key, "i_zero_share") <= FLAG; ks_ = g(key, "ii_zero_share") <= FLAG
                rows.append([f"best of {k}", n, f"{c6.fq(g(key, 'i_ratio_of_means')[ki])} (n={ki.sum()})", f"{c6.fq(g(key, 'ii_ratio_of_means')[ks_])} (n={ks_.sum()})"])
                SUM[f"{coll}|{key}"]["i_without_flagged"] = c6.q3(g(key, "i_ratio_of_means")[ki]); SUM[f"{coll}|{key}"]["ii_without_flagged"] = c6.q3(g(key, "ii_ratio_of_means")[ks_])
        c6.md(log, ["Search", "Seeds", "(i) winner's own held-out SD", "(ii) own SE"], rows)
    json.dump(c6.jsonable({"settings": {"TREP": TREP, "R2": R2, "flag_share": FLAG}, "per_landscape": RES, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
