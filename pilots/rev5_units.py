"""Inflation of the tuned score in three units.

Loaders come from rev5_reliability.py (which takes them from the existing scripts).

B4  Inflation of the selected configuration's score: best of k in {4, 8, 16, 64} random configurations on n in
    {1, 3, 5} seeds, score reported on the n selection seeds, minus its mean on held-out seeds. Seed splits are the
    original: RL-1 5 selection / 5 truth (arl_v2.py), RL-2 25 / 25 (arl_rep50.py), RL-3 3 / 2 or 5 / 5 for Acrobot
    (hporl_v3.analyse), SL 3 / 2 (taskset_full.py); the n selection seeds are a random n of the selection half, the
    truth is always the whole held-out half. The estimand is that of the original analysis (expectation over the seed split and over
    the draw of k configurations), computed differently: the draw of k configurations is integrated out exactly
    (rev5_reliability.exp_best, ties broken at random), and the seed splits are enumerated when there are at most
    3,000 of them (RL-1, RL-3, SL: no Monte Carlo error at all); RL-2 uses 2,000 random splits. Units:
      draft   d / (95th percentile - median of the held-out truth of ALL configurations + 1e-12), per seed split,
              then averaged (the definition of arl_v2.py / arl_rep50.py / taskset_full.py / hporl_v3.py);
      seed SD mean(d) / sqrt(mean over all configurations of the variance over ALL seeds);
      SE      mean(d) / (seed SD / sqrt(n)), the nominal standard error of the reported n-seed mean.
    Also kept: seed SD from the held-out half per split (small_search.py's definition) and mean(d)/mean(gap).
    Degenerate gap: (a) the gap between the 95th-percentile and the median configuration (means over all seeds) is
    below ONE pooled seed SD, or (b) more than HALF the configurations sit at the floor (their median run equals
    the landscape's lowest value). Both thresholds were proposed in a review of the original analysis; none was tuned.
    The original Monte Carlo procedure (random draw of k configurations, R repetitions) is also rerun
    (inflation_mc) to show what its medians are at the original repetition counts.
B5  The "Inflation of best-of-16 on one run" column of the Section 3.1 table: recomputed for the pools "all",
    "top quarter, same seeds" and "top quarter, cross-fit" in the unit the code uses (the gap within the pool) and
    in the all-configurations gap and seed-SD units.

Run:  python -I pilots/rev5_units.py
Writes pilots/out/rev5_units.json and pilots/out/rev5_units.log.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import itertools, json, math, os, sys, time, zlib
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.integrate import quad
sys.path.insert(0, "pilots"); sys.dont_write_bytecode = True      # leave no compiled copy of the imported script behind
import rev5_reliability as r5                      # has a __main__ guard: importing it runs nothing

T0 = time.time(); OUT = "pilots/out/rev5_units"; KS = (4, 8, 16, 64); NS = (1, 3, 5); NB = 10
_LOG = None


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    if _LOG: _LOG.write(s + "\n"); _LOG.flush()


r5.log = log                                       # loader messages go to this script's log


def nA_for(coll, S):
    return 3 if coll == "SL" else (S // 2 if coll in ("RL-1", "RL-2") else (3 if S == 5 else min(5, S // 2)))


def emax(k):
    """E[max of k independent standard normals]: inflation, in SE units, of the best of k equally good configurations."""
    return quad(lambda x: x * k * norm.pdf(x) * norm.cdf(x) ** (k - 1), -12, 12)[0]


def describe(Y):
    """Per-landscape facts behind the units and the degeneracy flags."""
    m = Y.mean(1); sd = math.sqrt(Y.var(1, ddof=1).mean()); gap = float(np.percentile(m, 95) - np.median(m)); lo = Y.min(); tol = 1e-9 * max(np.ptp(Y), 1e-300)
    o = {"C": int(Y.shape[0]), "S": int(Y.shape[1]), "seed_sd": sd, "gap_all_seeds": gap, "gap_over_sd": gap / sd if sd > 0 else np.inf,
         "share_cfg_at_floor": float((np.median(Y, 1) <= lo + tol).mean()), "share_runs_at_floor": float((Y <= lo + tol).mean()),
         "share_cfg_tied_at_best_mean": float((m >= m.max() - tol).mean()), "p95_equals_max": bool(np.percentile(m, 95) >= m.max() - tol)}
    o["flag_gap_below_1sd"] = bool(o["gap_over_sd"] < 1.0); o["flag_half_at_floor"] = bool(o["share_cfg_at_floor"] > 0.5)
    o["degenerate"] = bool(o["flag_gap_below_1sd"] or o["flag_half_at_floor"])
    return o


def sel_cases(S, nA, n, perm, max_enum=3000):
    """(selection seeds, truth seeds, exhaustive). Truth = S - nA seeds, selection = n of the other nA. Every distinct
    case once when there are at most max_enum; else one case per row of perm (truth = its last S - nA entries,
    selection = its first n, so the random cases are shared across n)."""
    nB = S - nA
    if math.comb(S, nB) * math.comb(nA, n) <= max_enum:
        c = [(sel, B) for B in itertools.combinations(range(S), nB) for sel in itertools.combinations([x for x in range(S) if x not in B], n)]
        return np.array([a for a, _ in c]), np.array([b for _, b in c]), True
    return perm[:, :n], perm[:, nA:], False


def inflation(Y, nA, R, rng, chunk=400):
    C, S = Y.shape; sd = math.sqrt(Y.var(1, ddof=1).mean()); perm = np.argsort(rng.random((R, S)), 1); out = {}
    for n in NS:
        if n > nA: continue
        sel, B, exact = sel_cases(S, nA, n, perm); acc = {k: [] for k in KS if k <= C}; scales = []
        for c0 in range(0, len(sel), chunk):
            YB = Y[:, B[c0:c0 + chunk]]; truth = YB.mean(2).T                    # cases x C
            scale = np.percentile(truth, 95, axis=1) - np.median(truth, axis=1); scales.append(scale)
            sdB = np.sqrt(YB.var(2, ddof=1).mean(0)) if YB.shape[2] > 1 else np.full(len(scale), np.nan)
            X = Y[:, sel[c0:c0 + chunk]].mean(2).T
            for k, (d,) in r5.exp_best(X, [X - truth], tuple(acc)).items():
                acc[k].append(np.stack([d, d / (scale + 1e-12), d / (sdB + 1e-12)], 1))
        scales = np.concatenate(scales)
        if n == 1: out["mean_gap_truth"] = float(scales.mean()); out["share_reps_gap_zero"] = float((scales <= 1e-9).mean())
        for k, v in acc.items():
            v = np.concatenate(v); md = v[:, 0].mean(); se = np.zeros(3) if exact else v.std(0, ddof=1) / math.sqrt(len(v))
            bt = None if exact else np.array([x.mean(0) for x in np.array_split(v, NB)])     # batches of random splits, for the Monte Carlo error of collection summaries
            out[f"k{k}_n{n}"] = {"raw": float(md), "draft": float(v[:, 1].mean()), "sd": float(md / sd) if sd > 0 else np.nan, "se": float(md * math.sqrt(n) / sd) if sd > 0 else np.nan,
                                 "sd_heldout": float(v[:, 2].mean()), "ratio_of_means": float(md / scales.mean()) if scales.mean() > 0 else np.nan, "cases": int(len(v)), "exhaustive": bool(exact),
                                 "mc_se_draft": float(se[1]), "mc_se_sd": float(se[0] / sd) if sd > 0 else np.nan}
            if bt is not None: out[f"k{k}_n{n}"].update({"batch_draft": [float(x) for x in bt[:, 1]], "batch_sd": [float(x / sd) if sd > 0 else np.nan for x in bt[:, 0]]})
    return out


def inflation_mc(Y, nA, R, rng, nb, ks=(4, 8, 16, 64), ns=(1, 3, 5), chunk=250):
    """the original Monte Carlo procedure (arl_v2.py and the others): per repetition one seed split and one random
    order of configurations, best of the first k on the first n selection seeds. Returns per-batch means only; used
    to show what the original medians are at its own repetition counts."""
    C, S = Y.shape; kmax = min(max(ks), C); sd = math.sqrt(Y.var(1, ddof=1).mean()); acc = {}
    for r0 in range(0, R, chunk):
        r = min(chunk, R - r0); ar = np.arange(r)
        perm = np.argsort(rng.random((r, S)), 1); A = perm[:, :nA]; B = perm[:, nA:]
        YB = Y[:, B]; truth = YB.mean(2).T
        scale = np.percentile(truth, 95, axis=1) - np.median(truth, axis=1)
        sdB = np.sqrt(YB.var(2, ddof=1).mean(0)) if YB.shape[2] > 1 else np.full(r, np.nan)
        o = np.argsort(rng.random((r, C)), 1)[:, :kmax]         # random order of configurations, prefixes nested
        X = Y[o[:, :, None], A[:, None, :]]; to = np.take_along_axis(truth, o, 1)
        for n in ns:
            if n > nA: continue
            Xn = X[:, :, :n].mean(2)
            for k in ks:
                if k > C: continue
                b = np.argmax(Xn[:, :k], 1); d = Xn[ar, b] - to[ar, b]       # first maximum of a random order = random tie-break
                acc.setdefault((k, n), []).append(np.stack([d, d / (scale + 1e-12), d / (sdB + 1e-12)], 1))
    out = {}
    for (k, n), v in acc.items():
        bt = np.array([x.mean(0) for x in np.array_split(np.concatenate(v), nb)])
        out[f"k{k}_n{n}"] = {"batch_draft": [float(x) for x in bt[:, 1]], "batch_sd": [float(x / sd) if sd > 0 else np.nan for x in bt[:, 0]], "batch_sd_heldout": [float(x) for x in bt[:, 2]]}
    return out


def measure_units(Yq, pool, rng, R=500, k=16):
    """topq_crossfit.measure / reliability_curve.stats with the numerator also expressed in other units. Yq: all
    configurations x the seeds available for measurement; pool: indices of the pool's configurations. Seed cases
    enumerated for S <= 10, draw of k configurations integrated out exactly."""
    Z = Yq[pool]; n, S = Z.shape
    if n < k or np.ptp(Z.mean(1)) < 1e-9: return None
    a0, Bm, exact = r5.one_run_cases(S, rng, R)
    ta = Yq[:, Bm].mean(2); tp = ta[pool]                       # truth, C x cases and pool x cases
    gp = np.percentile(tp, 95, axis=0) - np.median(tp, axis=0); ga = np.percentile(ta, 95, axis=0) - np.median(ta, axis=0)
    sc = Z[:, a0].T; (d,) = r5.exp_best(sc, [sc - tp.T], (k,))[k]
    okp, oka = gp > 1e-9, ga > 1e-9; sda = math.sqrt(Yq.var(1, ddof=1).mean()); sdp = math.sqrt(Z.var(1, ddof=1).mean())
    return {"pool_gap": float(np.mean(d[okp] / gp[okp])) if okp.any() else np.nan, "all_gap": float(np.mean(d[oka] / ga[oka])) if oka.any() else np.nan,
            "all_sd": float(d.mean() / sda) if sda > 0 else np.nan, "pool_sd": float(d.mean() / sdp) if sdp > 0 else np.nan,
            "gap_ratio_pool_over_all": float(gp.mean() / ga.mean()) if ga.mean() > 0 else np.nan, "sd_ratio_pool_over_all": float(sdp / sda) if sda > 0 else np.nan,
            "mc_se_pool_gap": 0.0 if exact else (float(np.std(d[okp] / gp[okp], ddof=1) / math.sqrt(okp.sum())) if okp.sum() > 1 else np.nan), "share_cases_pool_gap_zero": float(1 - okp.mean())}


def label_check(coll, name, Y):
    rng = np.random.default_rng([512, zlib.crc32(f"{coll}|{name}".encode())]); C, S = Y.shape; q = C // 4
    if C < 64 or np.ptp(Y.mean(1)) < 1e-9: return None
    o = {"all": measure_units(Y, np.arange(C), rng), "topq_same": measure_units(Y, np.argsort(-Y.mean(1))[:q], rng)}
    nP = r5.nP_for(coll, S); subs = r5.seed_subsets(S, nP, rng, max_enum=252, n_rand=20)[0]; acc = []
    for P in subs:
        Q = np.setdiff1d(np.arange(S), P); m = measure_units(Y[:, Q], r5.top_by(Y[:, P].mean(1), q, rng), rng, R=100)
        if m: acc.append(m)
    if acc:
        o["topq_cross"] = r5.nanmean_dicts(acc); o["topq_cross"]["mc_se_pool_gap"] = float(math.sqrt(np.nanmean([a["mc_se_pool_gap"] ** 2 for a in acc]) / len(acc)))
    else: o["topq_cross"] = None
    return o


def summ(v, clusters, keep=None):
    v = np.asarray(v, float); cl = np.asarray(clusters)
    if keep is not None: v, cl = v[keep], cl[keep]
    ok = np.isfinite(v); v, cl = v[ok], cl[ok]
    if len(v) == 0: return None
    return {"median": [float(x) for x in r5.cboot(cl, lambda i: np.median(v[i]))], "mean": [float(x) for x in r5.cboot(cl, lambda i: np.mean(v[i]))],
            "n": int(len(v)), "n_positive": int((v > 0).sum()), "min": float(v.min()), "max": float(v.max())}


def main():
    global _LOG
    _LOG = open(OUT + ".log", "w"); res = {"notes": []}; limit = int(os.environ.get("REV5_SL_LIMIT", "0"))
    log(f"rev5_units.py  numpy {np.__version__}")
    colls = {"RL-1": r5.load_rl1(), "RL-2": r5.load_rl2()}; colls["RL-3"] = r5.load_rl3(res["notes"]); log(f"RL loaded at {time.time() - T0:.0f}s")
    R = {"RL-1": 2000, "RL-2": 2000, "RL-3": 2000, "SL": 2000}            # random seed splits where they are not enumerated (RL-2 only)
    RMC = {"RL-1": (2000, 10), "RL-2": (2000, 10), "RL-3": (2000, 10), "SL": (200, 5)}   # draft-style Monte Carlo: repetitions, batches
    INF = {c: {} for c in R}; MC = {c: {} for c in R}; DESC = {c: {} for c in R}; CL = {c: {} for c in R}; LAB = {c: {} for c in R}

    def one(coll, name, cl, Y, Ylab):
        if np.ptp(Y.mean(1)) < 1e-9: return
        rng = np.random.default_rng([511, zlib.crc32(f"{coll}|{name}".encode())]); nA = nA_for(coll, Y.shape[1])
        DESC[coll][name] = describe(Y); CL[coll][name] = cl; INF[coll][name] = inflation(Y, nA, R[coll], rng)
        MC[coll][name] = inflation_mc(Y, nA, RMC[coll][0], rng, RMC[coll][1], ks=(4, 8, 16, 64) if coll != "SL" else (16, 64), ns=(1, 3, 5))
        lab = label_check(coll, name, Ylab)
        if lab: LAB[coll][name] = lab

    for coll in ("RL-1", "RL-2", "RL-3"):
        for name, cl, Y in colls[coll]: one(coll, name, cl, Y, Y)
        log(f"{coll} done at {time.time() - T0:.0f}s")
    n_sl = 0
    for f in r5.sl_files():
        Yt = r5.taskset_load(f)                       # floor from the ten checkpoints, as taskset_full.py (Section 3.3)
        if Yt is None or np.ptp(Yt[:, :, -1].mean(1)) < 1e-9: continue
        Yc = r5.clip(-np.load(f)["ys"][:, :, -1, 1])  # floor from the final checkpoint, as reliability_curve.py (Section 3.1)
        name = os.path.basename(f)[:-4]; one("SL", name, name.split("_")[0], Yt[:, :, -1], Yc); n_sl += 1
        if n_sl % 200 == 0: log(f"   SL {n_sl} tasks at {time.time() - T0:.0f}s")
        if limit and n_sl >= limit: break
    log(f"SL done ({n_sl} tasks, all used, no subsampling{' EXCEPT debugging limit' if limit else ''}) at {time.time() - T0:.0f}s")
    res.update({"R_random_splits": R, "R_draft_style_mc": RMC, "per_landscape": INF, "draft_style_mc": MC, "describe": DESC, "label_check_per_landscape": LAB})
    fnum = lambda x: ("%.2f" % x) if abs(x) < 1e3 else ("%.2g" % x)
    f3 = lambda t, fmt=None: f"{fnum(t[0])} [{fnum(t[1])}, {fnum(t[2])}]"

    # ------------------------------------------------------------------ degenerate gaps
    log("\n## B4a. Landscapes with a degenerate 95th-percentile-to-median gap\n")
    log("Flag (a): gap (configuration means over all seeds) < 1 pooled seed SD. Flag (b): more than half the configurations have their median run at the landscape's lowest value.\n")
    DEG = {}
    for c in R:
        names = list(INF[c]); d = [n for n in names if DESC[c][n]["degenerate"]]; DEG[c] = d; gs = [DESC[c][n]["gap_over_sd"] for n in names]
        log(f"{c}: {len(d)} of {len(names)} flagged ((a) {sum(DESC[c][n]['flag_gap_below_1sd'] for n in names)}, (b) {sum(DESC[c][n]['flag_half_at_floor'] for n in names)}, both {sum(DESC[c][n]['flag_gap_below_1sd'] and DESC[c][n]['flag_half_at_floor'] for n in names)}); "
            f"gap / seed SD over all landscapes: median {np.median(gs):.2f}, quartiles {np.percentile(gs, 25):.2f} to {np.percentile(gs, 75):.2f}, minimum {min(gs):.3f}; "
            f"95th percentile tied with the best configuration in {sum(DESC[c][n]['p95_equals_max'] for n in names)}; landscapes with zero seed variance (no noise, seed-SD units undefined): {sum(DESC[c][n]['seed_sd'] == 0 for n in names)}")
        if c != "SL":
            for n in d: log(f"   {n:36s} gap/SD {DESC[c][n]['gap_over_sd']:.2f}  configurations at floor {DESC[c][n]['share_cfg_at_floor']:.2f}  runs at floor {DESC[c][n]['share_runs_at_floor']:.2f}  flags {'a' if DESC[c][n]['flag_gap_below_1sd'] else ''}{'b' if DESC[c][n]['flag_half_at_floor'] else ''}")
        else:
            fam = pd.Series([n.split('_')[0] for n in d]).value_counts(); log("   by family: " + ", ".join(f"{k} {v}" for k, v in fam.items()))
            log("   (gap / seed SD; b = flag (b)) " + "; ".join(f"{n} ({DESC[c][n]['gap_over_sd']:.2f}{', b' if DESC[c][n]['flag_half_at_floor'] else ''})" for n in sorted(d, key=lambda n: DESC[c][n]['gap_over_sd'])))
    res["degenerate"] = DEG
    log("\nLandscapes where the held-out gap is exactly zero (<= 1e-9) in some seed splits, so that the original '+ 1e-12' guard divides by 1e-12 (share of splits): "
        + "; ".join(f"{c}: " + (", ".join(f"{n} {INF[c][n]['share_reps_gap_zero']:.3f}" for n in INF[c] if INF[c][n]["share_reps_gap_zero"] > 0) or "none") for c in R))

    # ------------------------------------------------------------------ B4 tables
    SUM = {}; EM = {k: emax(k) for k in KS}; res["emax"] = EM
    for c in R:
        names = list(INF[c]); cl = [CL[c][n] for n in names]; keep = np.array([not DESC[c][n]["degenerate"] for n in names]); SUM[c] = {"n": len(names), "n_clusters": len(set(cl)), "n_kept": int(keep.sum())}
        for k in KS:
            for n in NS:
                key = f"k{k}_n{n}"; have = np.array([key in INF[c][x] for x in names])
                if have.sum() < max(2, len(names) // 2): continue      # n = 5 needs five selection seeds (RL-3: Acrobot only)
                g = lambda u: np.array([INF[c][x][key][u] if key in INF[c][x] else np.nan for x in names], float); s = {}
                for u in ("draft", "sd", "se", "sd_heldout", "ratio_of_means"): s[u] = summ(g(u), cl)
                s["draft_without_degenerate"] = summ(g("draft"), cl, keep); s["sd_without_degenerate"] = summ(g("sd"), cl, keep); s["se_without_degenerate"] = summ(g("se"), cl, keep)
                s["draft_only_degenerate"] = summ(g("draft"), cl, ~keep) if (~keep).sum() >= 2 else None
                s["exhaustive"] = bool(all(INF[c][x][key]["exhaustive"] for x in names if key in INF[c][x]))
                for u in ("draft", "sd"):                            # Monte Carlo error of the collection summary, from 10 batches of seed splits (zero when enumerated)
                    bt = np.array([INF[c][x][key].get("batch_" + u, [INF[c][x][key][u]] * NB) for x in names if key in INF[c][x]], float)
                    s[f"mc_se_median_{u}"] = float(np.std(np.nanmedian(bt, 0), ddof=1) / math.sqrt(NB)); s[f"mc_se_mean_{u}"] = float(np.std(np.nanmean(bt, 0), ddof=1) / math.sqrt(NB))
                s["mc_se_landscape_median_draft"] = float(np.nanmedian(g("mc_se_draft"))); s["mc_se_landscape_median_sd"] = float(np.nanmedian(g("mc_se_sd")))
                SUM[c][key] = s
    res["summary"] = SUM
    for u, title in (("draft", "the original unit (95th-percentile-to-median gap of the held-out truth, all configurations)"), ("draft_without_degenerate", "the original unit, degenerate-gap landscapes removed"),
                     ("sd", "units of the pooled within-configuration seed SD"), ("se", "units of the standard error of an n-seed mean (seed SD / sqrt(n))")):
        for stat in ("median", "mean"):
            log(f"\n## B4. Inflation of the selected score, {title}: {stat} over landscapes or tasks [95% interval, clusters resampled]\n")
            rows = []
            for k in KS:
                for n in NS:
                    key = f"k{k}_n{n}"; row = [f"best of {k}", n]
                    for c in R:
                        s = SUM[c].get(key); row.append(f3(s[u][stat]) + (f" (n={s[u]['n']})" if u.endswith("degenerate") else "") if s and s.get(u) else "n/a")
                    if u == "se": row.append(f"{EM[k]:.2f}")
                    rows.append(row)
            r5.md_table(["Search", "Seeds"] + [f"{c}" for c in R] + (["ceiling: k equally good configurations"] if u == "se" else []), rows)
    log("\nNumber of landscapes in the seed-SD and SE tables: " + ", ".join(f"{c} {SUM[c]['k16_n1']['sd']['n']} of {SUM[c]['n']}" for c in R) + " (landscapes with zero seed variance are left out: their inflation is exactly zero and the unit is undefined).")
    log("Positive in how many landscapes (seed-SD units), and range: " + "; ".join(f"{c} best of 16 on 3: {SUM[c]['k16_n3']['sd']['n_positive']} of {SUM[c]['k16_n3']['sd']['n']}, {SUM[c]['k16_n3']['sd']['min']:+.2f} to {SUM[c]['k16_n3']['sd']['max']:+.2f}" for c in R))
    log("\nMonte Carlo error. RL-1, RL-3 and SL: every seed split enumerated and the draw of k configurations integrated out, so the per-landscape values carry none. RL-2: 2,000 random seed splits; standard error of the collection median / mean from 10 batches, and the median standard error of one landscape:\n")
    r5.md_table(["Search", "Seeds", "RL-2 draft unit: median / mean / one landscape", "RL-2 seed-SD units: median / mean / one landscape"],
                [[f"best of {k}", n, "%.3f / %.3f / %.3f" % (SUM["RL-2"][f"k{k}_n{n}"]["mc_se_median_draft"], SUM["RL-2"][f"k{k}_n{n}"]["mc_se_mean_draft"], SUM["RL-2"][f"k{k}_n{n}"]["mc_se_landscape_median_draft"]),
                  "%.3f / %.3f / %.3f" % (SUM["RL-2"][f"k{k}_n{n}"]["mc_se_median_sd"], SUM["RL-2"][f"k{k}_n{n}"]["mc_se_mean_sd"], SUM["RL-2"][f"k{k}_n{n}"]["mc_se_landscape_median_sd"])] for k in KS for n in NS])
    log("Exhaustive enumeration in every landscape: " + "; ".join(f"{c}: " + ", ".join(f"{key} {'yes' if SUM[c][key]['exhaustive'] else 'no'}" for key in ("k16_n1", "k16_n3", "k16_n5") if key in SUM[c]) for c in R))

    # ------------------------------------------------------------------ baselines against the original files
    log("\n## B4b. Recomputed baselines against the files behind the original analysis\n")
    log("'Draft-style' = this script's rerun of the original Monte Carlo procedure, cut into batches of the size shown; its column gives the mean and SD over batches of the collection statistic at that many repetitions. z = (draft file - that mean) / SD rescaled to the original repetition count: is the original number a typical draw of its own estimator? 'Exact' = this script's value (RL-2: 2,000 random splits).\n")
    BASE = []
    def cmp(label, coll, key, unit, stat, theirs, R_theirs):
        s = SUM[coll].get(key)
        if not s or key not in next(iter(MC[coll].values())): return
        fn = np.nanmedian if stat == "median" else np.nanmean; mcu = {"draft": "batch_draft", "sd": "batch_sd", "sd_heldout": "batch_sd_heldout"}[unit]
        bt = np.array([MC[coll][x][key][mcu] for x in MC[coll] if key in MC[coll][x]], float); bs = fn(bt, 0); Rb = RMC[coll][0] // RMC[coll][1]
        sd_t = float(np.std(bs, ddof=1) * math.sqrt(Rb / R_theirs)); z = (theirs - bs.mean()) / (sd_t + 1e-300); exact = s[unit][stat][0]
        BASE.append({"what": label, "collection": coll, "cell": key, "unit": unit, "stat": stat, "draft_file": float(theirs), "exact": float(exact), "draft_style_batch_R": Rb, "draft_style_mean": float(bs.mean()), "draft_style_sd": float(np.std(bs, ddof=1)),
                     "sd_at_draft_R": sd_t, "z_draft_vs_own_estimator": float(z), "exact_minus_draft": float(exact - theirs), "draft_not_a_typical_draw": bool(abs(z) > 2), "exact_beyond_draft_mc": bool(abs(exact - theirs) > 2 * sd_t)})
    a2 = json.load(open("pilots/out/arl_v2.json")); a50 = json.load(open("pilots/out/arl_rep50.json")); ts = json.load(open("pilots/out/taskset_full.json")); h3 = json.load(open("pilots/out/hporl_v3.json")); ss = json.load(open("pilots/out/small_search.json"))
    for k in (16, 64):
        for n in (1, 3, 5):
            cmp("arl_v2.json (R=200)", "RL-1", f"k{k}_n{n}", "draft", "median", np.median([a2[x]["C"][f"k{k}_n{n}_naive"] for x in INF["RL-1"]]), 200)
            cmp("arl_rep50.json (R=200)", "RL-2", f"k{k}_n{n}", "draft", "median", np.median([a50[x]["C"][f"k{k}_n{n}_naive"] for x in INF["RL-2"]]), 200)
            if n < 5: cmp("taskset_full.json (R=40)", "SL", f"k{k}_n{n}", "draft", "median", np.median([ts[x][f"C_k{k}_n{n}_naive"] for x in INF["SL"] if x in ts]), 40)
    for k in (8, 16, 64):
        for n in (1, 3):
            for stat in ("median", "mean"):
                cmp("hporl_v3.json, 27 landscapes (R=2000)", "RL-3", f"k{k}_n{n}", "draft", stat, (np.median if stat == "median" else np.mean)([h3[x][f"infl_k{k}_n{n}"] for x in INF["RL-3"]]), 2000)
    for c in ("RL-1", "RL-2"):
        for k in (4, 8, 16):
            for n in (1, 3, 5):
                cmp("small_search.json (R=300)", c, f"k{k}_n{n}", "draft", "median", ss[f"{c}|k{k}|n{n}"]["spread_units"][0], 300)
                cmp("small_search.json (R=300), seed SD from the held-out half", c, f"k{k}_n{n}", "sd_heldout", "median", ss[f"{c}|k{k}|n{n}"]["seed_sd_units"][0], 300)
    res["baseline_check"] = BASE; ff = lambda x: fnum(x) if abs(x) >= 1e3 else f"{x:.3f}"
    r5.md_table(["Source", "Collection", "Cell", "Unit", "Statistic", "Draft file", "Exact (here)", "Draft-style rerun: batch size, mean, SD", "z of the original number", "Exact minus draft", "Exact beyond 2 SD of the original own Monte Carlo error"],
                [[b["what"], b["collection"], b["cell"], b["unit"], b["stat"], ff(b["draft_file"]), ff(b["exact"]), f"R={b['draft_style_batch_R']}: {ff(b['draft_style_mean'])}, {ff(b['draft_style_sd'])}", f"{b['z_draft_vs_own_estimator']:+.1f}",
                  f"{b['exact_minus_draft']:+.3f}" if abs(b["exact_minus_draft"]) < 1e3 else fnum(b["exact_minus_draft"]), "YES" if b["exact_beyond_draft_mc"] else "no"] for b in BASE])
    nb = len(BASE)
    log(f"\n{sum(b['draft_not_a_typical_draw'] for b in BASE)} of {nb} draft numbers lie more than 2 SD from the mean of their own estimator (about {0.0455 * nb:.0f} expected by chance; the SDs come from 5 or 10 batches and are rough; cells share repetitions). "
        f"{sum(b['exact_beyond_draft_mc'] for b in BASE)} of {nb} exact values differ from the original number by more than 2 SD of the original Monte Carlo error.")
    # how the median of a Monte Carlo mean depends on the number of repetitions
    log("\nMedian over landscapes of the original analysis-style Monte Carlo estimate as a function of repetitions per landscape (draft unit), against the exact value:\n")
    rows = []; RDEP = {}
    for c in R:
        Rb = RMC[c][0] // RMC[c][1]; nbt = RMC[c][1]
        for key in ("k16_n1", "k16_n3", "k64_n1", "k64_n3"):
            bt = np.array([MC[c][x][key]["batch_draft"] for x in MC[c] if key in MC[c][x]], float); cells = {}
            for g in sorted({1, 2, nbt // 2, nbt}):
                grp = [list(range(i, i + g)) for i in range(0, nbt - g + 1, g)]; cells[Rb * g] = float(np.mean([np.nanmedian(bt[:, gg].mean(1)) for gg in grp]))
            RDEP[f"{c}|{key}"] = {"by_R": cells, "exact": SUM[c][key]["draft"]["median"][0]}
            rows.append([c, key, "; ".join(f"R={a}: {b:.4f}" for a, b in cells.items()), f"{SUM[c][key]['draft']['median'][0]:.4f}"])
    res["median_vs_repetitions"] = RDEP
    r5.md_table(["Collection", "Cell", "Draft-style median at R repetitions", "Exact"], rows)

    # ------------------------------------------------------------------ B5
    log("\n## B5. The 'Inflation of best-of-16 on one run' column of the Section 3.1 table, by pool and unit (median over landscapes or tasks)\n")
    LS = {}; rows = []
    for c in R:
        names = list(LAB[c])
        for pool in ("all", "topq_same", "topq_cross"):
            ok = [n for n in names if LAB[c][n][pool]]; s = {"n": len(ok)}
            for u in ("pool_gap", "all_gap", "all_sd", "pool_sd", "gap_ratio_pool_over_all", "sd_ratio_pool_over_all"):
                s[u] = summ([LAB[c][n][pool][u] for n in ok], [CL[c][n] for n in ok])
            s["mc_se_landscape_median_pool_gap"] = float(np.nanmedian([LAB[c][n][pool]["mc_se_pool_gap"] for n in ok])); LS[f"{c}|{pool}"] = s
            rows.append([c, pool, s["n"]] + [f3(s[u]["median"]) if s[u] else "n/a" for u in ("pool_gap", "all_gap", "all_sd", "pool_sd", "gap_ratio_pool_over_all", "sd_ratio_pool_over_all")] + [f"{s['mc_se_landscape_median_pool_gap']:.3f}"])
    res["label_check"] = LS
    r5.md_table(["Collection", "Pool", "n", "Unit in the code: gap within the pool", "gap of all configurations", "seed SD, all configurations", "seed SD of the pool", "pool gap / all gap", "pool seed SD / all seed SD", "median MC SE of one landscape (pool-gap unit)"], rows)
    rc = pd.read_csv("pilots/out/reliability_curve.csv"); tc = pd.read_csv("pilots/out/topq_crossfit.csv"); rows = []; LB = {}
    for c in ("RL-1", "RL-2", "SL"):
        r = rc[rc["domain"] == ("SL" if c == "SL" else "RL")]
        if c == "RL-1": r = r[~r["name"].str.startswith("r50_")]
        if c == "RL-2": r = r[r["name"].str.startswith("r50_")]
        t = tc[(tc.coll == c) & tc["name"].isin(list(LAB[c]))]; r = r[r["name"].str.replace("^r50_", "", regex=True).isin(list(LAB[c]))]
        LB[c] = {"draft_all": float(r[r.pool == "all"].curse.median()), "draft_topq_reliability_curve": float(r[r.pool == "topq"].curse.median()), "draft_same": float(t.infl_same.median()), "draft_cross": float(t.infl_cross.median()),
                 "rev5_all": LS[f"{c}|all"]["pool_gap"]["median"][0], "rev5_same": LS[f"{c}|topq_same"]["pool_gap"]["median"][0], "rev5_cross": LS[f"{c}|topq_cross"]["pool_gap"]["median"][0]}
        b = LB[c]; rows.append([c, f"{b['draft_all']:.3f} / {b['rev5_all']:.3f}", f"{b['draft_same']:.3f} (reliability_curve.csv: {b['draft_topq_reliability_curve']:.3f}) / {b['rev5_same']:.3f}", f"{b['draft_cross']:.3f} / {b['rev5_cross']:.3f}"])
    res["label_check_baseline"] = LB
    log("\nBaseline for that column: original files (reliability_curve.csv, 40 repetitions; topq_crossfit.csv, 200 repetitions on RL and 40 on SL) / exact value here\n")
    r5.md_table(["Collection", "all: draft / here", "top quarter same seeds: draft / here", "top quarter cross-fit: draft / here"], rows)
    res["runtime_s"] = time.time() - T0; res["sl_tasks_used"] = n_sl
    json.dump(res, open(OUT + ".json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"\ndone in {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
