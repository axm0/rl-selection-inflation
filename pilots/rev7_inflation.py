"""Inflation at 2 and 4 seeds, with inputs for the variance ratio as a predictor and for RL-3,
and the reproduction check of Tables 2 and 3 of an early draft of the paper.

Run:  python -I -B pilots/rev7_inflation.py TAG COLLECTIONS [workers, default 2]
      TAG = rl12, COLLECTIONS = RL-1,RL-2            -> pilots/out/rev7_inflation_rl12.{log,json,npz}
      TAG = rl3,  COLLECTIONS = RL-3:main,RL-3:floor_min,RL-3:missing_failed  -> pilots/out/rev7_inflation_rl3.{log,json,npz}


Search: best of k in {4, 8, 16, 64} random configurations on n in {1, 2, 3, 4, 5} seeds, shared seed indices, ties at
random (seeded), the draw of k integrated out (rev7_common / rev6_common).

MEASURED inflation, per landscape (pooled-seed-SD units = raw / sqrt(mean within-configuration variance, all seeds)):
  E[winner's mean on its n selection seeds - its mean on ALL other seeds], over selection subsets of all S seeds
  (S = 10: every subset, N_TIE replicates of the random tie keys; S = 50: R_MEAS random subsets). By the identity
  checked separately this equals the original design (selection inside a half A, truth = the other half B) and has no
  truth-split Monte Carlo error. Also per cell: the winner's own standard error E[se] (inflation in own standard
  errors = E[d] / E[se], a ratio of means), share of searches with se = 0, share with d > se, share with the truth
  below the winner's own 95% t-interval, E[own held-out seed SD].
MODEL INPUTS, per split of the seeds into halves A and B (S = 10: all 252; S = 50: N_SPLIT random splits):
  formula_A   e_k (sw2 / n) / sqrt(sb2 + sw2 / n), variance components from the one-way ANOVA of A (as rev6_predict (a));
  formula_B   the same from B;
  vr_A        top-quarter variance ratio from A alone, cross-fitted inside A: quarter chosen on nA // 2 seeds of A,
              seed variance of the quarter over that of all configurations on the other seeds of A (S = 10: all 10
              sub-splits 2 / 3; S = 50: N_SUB random sub-splits 12 / 13). No B seed enters.
  meas_B      the inflation measured entirely inside B (selection subset of B, truth = the rest of B): S = 10, every
              subset of B for n <= 4 (n = 5 leaves no truth seed); S = 50, R_IN random subsets per split and n.
  So (formula_A, vr_A) against meas_B is a three-way disjoint design: model inputs, selection and truth share no seed.
ALSO  vr_all  the original variance ratio (rev6_predict.features): quarter chosen on a random half of ALL seeds, variance
              on the other half, mean of 40 random halvings. It uses the truth seeds.
Monte Carlo error: per landscape from N_BATCH batches (tie-key replicates for S = 10, batches of subsets for S = 50);
for a collection median the batches are carried through the median.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": import sys; _paths.need_data() if "rl3" not in sys.argv else None
import json, math, sys, zlib
from multiprocessing import Pool
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6
import rev7_common as c7

KS = (4, 8, 16, 64); NS = (1, 2, 3, 4, 5)
R_MEAS = 30000; N_BATCH = 6; N_SPLIT = 300; R_IN = 150; N_SUB = 6
SLICE = [(k, n) for k in (4, 8, 16) for n in (3, 5)]          # the six cells of the paper's headline slice


def one(args):
    coll, li, name, env, Y = args
    rng = np.random.default_rng([710, li, zlib.crc32(coll.encode())]); C, S = Y.shape; nA = S // 2; tol = c6.TIE_REL * np.ptp(Y)
    sd = math.sqrt(Y.var(1, ddof=1).mean()); res = {"name": name, "env": env, "C": C, "S": S, "sd": sd, "icc": c6.anova1(Y)["icc"], "cells": {}}
    ns = [n for n in NS if n <= S - 2]
    # ---------------------------------------------------------------- measured (identity design)
    for n in ns:
        sel, exact = c7.subsets(S, n, rng, 300, R_MEAS); nsub = len(sel)
        if exact: sel = np.tile(sel, (N_BATCH, 1))
        o = c7.measure(Y, sel, KS, rng, tol)
        for k in o:
            g = lambda a: np.array([x.mean() for x in np.array_split(o[k][a], N_BATCH)]); cell = {"exact_subsets": bool(exact), "n_subsets": int(nsub)}
            b = g("d"); cell["meas"] = float(b.mean() / sd) if sd > 0 else float("nan"); cell["meas_mcse"] = float(b.std(ddof=1) / math.sqrt(N_BATCH) / sd) if sd > 0 else float("nan")
            cell["meas_batches"] = (b / sd).tolist() if sd > 0 else [float("nan")] * N_BATCH; cell["meas_raw"] = float(b.mean())
            for a in ("se", "zero_se", "above1", "tmiss", "s_held"):
                if a in o[k]: cell[a] = float(o[k][a].mean())
            res["cells"][f"k{k}_n{n}"] = cell
    # ---------------------------------------------------------------- model inputs per split, and the measurement inside B
    if math.comb(S, nA) <= 252: splits = [(np.array(A), np.array([x for x in range(S) if x not in A])) for A in __import__("itertools").combinations(range(S), nA)]
    else: splits = [(p[:nA], p[nA:]) for p in (rng.permutation(S) for _ in range(N_SPLIT))]
    nP = nA // 2; FA = np.full((len(splits), len(KS), len(NS)), np.nan); FB = FA.copy(); MB = FA.copy(); VR = np.full(len(splits), np.nan); ICCA = np.full(len(splits), np.nan)
    for si, (A, B) in enumerate(splits):
        fa, an = c7.formula(Y[:, A], KS, NS); fb, _ = c7.formula(Y[:, B], KS, NS); ICCA[si] = an["icc"]
        for ki, k in enumerate(KS):
            for ni, n in enumerate(NS): FA[si, ki, ni] = fa[(k, n)]; FB[si, ki, ni] = fb[(k, n)]
        if nP >= 1 and nA - nP >= 2:
            if math.comb(nA, nP) <= 10: subs = [np.array(P) for P in __import__("itertools").combinations(range(nA), nP)]
            else: subs = [rng.permutation(nA)[:nP] for _ in range(N_SUB)]
            VR[si] = np.nanmean([c7.vr_crossfit(Y, A[P], np.setdiff1d(A, A[P]), rng) for P in subs])
        YB = Y[:, B]; nB = len(B)
        for ni, n in enumerate(NS):
            if n > nB - 1: continue
            sel, exact = c7.subsets(nB, n, rng, 300, R_IN); o = c7.measure(YB, sel, KS, rng, tol)
            for ki, k in enumerate(KS):
                if k in o: MB[si, ki, ni] = o[k]["d"].mean()
    vr_all = []
    for _ in range(40):
        p = rng.permutation(S); vr_all.append(c7.vr_crossfit(Y, p[: S // 2], p[S // 2:], rng))
    res["vr_all"] = float(np.nanmean(vr_all)); res["vr_A_mean"] = float(np.nanmean(VR)); res["icc_A_mean"] = float(ICCA.mean()); res["n_splits"] = len(splits)
    for ki, k in enumerate(KS):
        for ni, n in enumerate(NS):
            key = f"k{k}_n{n}"
            if key not in res["cells"]: continue
            c = res["cells"][key]; c["formula"] = float(FA[:, ki, ni].mean() / sd) if sd > 0 else float("nan")
            c["formula_mcse"] = 0.0 if math.comb(S, nA) <= 252 else float(FA[:, ki, ni].std(ddof=1) / math.sqrt(len(splits)) / sd)
            c["measB_mean"] = float(np.nanmean(MB[:, ki, ni]) / sd) if sd > 0 and np.isfinite(MB[:, ki, ni]).any() else float("nan")
    return coll, res, {"FA": FA / sd if sd > 0 else FA, "FB": FB / sd if sd > 0 else FB, "MB": MB / sd if sd > 0 else MB, "VR": VR}


def summarise(coll, L, log, SUM):
    env = [r["env"] for r in L]; S = L[0]["S"]; g = lambda key, a: np.array([r["cells"][key].get(a, np.nan) if key in r["cells"] else np.nan for r in L], float)
    log(f"\n## {coll}: {len(L)} landscapes in {len(set(env))} environments; seeds per configuration {sorted(set(r['S'] for r in L))}; configurations {min(r['C'] for r in L)} to {max(r['C'] for r in L)}; reliability of one run, median {np.median([r['icc'] for r in L]):.3f}\n")
    log("Measured inflation (pooled seed SDs): median over landscapes [95% interval, environments resampled] (Monte Carlo s.e. of the median); formula: median over landscapes; ratio of medians; median over landscapes of formula / measured; median relative error |formula - measured| / measured; landscapes within 20%; nominal-s.e. units: measured median and the ceiling e_k.\n")
    rows = []
    for k in KS:
        for n in NS:
            key = f"k{k}_n{n}"; y = g(key, "meas")
            if not np.isfinite(y).any(): continue
            x = g(key, "formula"); ci = c7.med_ci(y, env); bat = np.array([r["cells"][key]["meas_batches"] for r in L]); mcse = float(np.nanmedian(bat, 0).std(ddof=1) / math.sqrt(bat.shape[1]))
            ok = np.isfinite(y) & (y > 0); rel = np.abs(x[ok] - y[ok]) / y[ok]; rat = x[ok] / y[ok]
            SUM[f"{coll}|{key}"] = {"meas_median": ci, "meas_median_mcse": mcse, "formula_median": float(np.nanmedian(x)), "ratio_of_medians": float(np.nanmedian(x) / np.nanmedian(y)), "median_of_ratios": float(np.median(rat)),
                                    "med_rel_err": float(np.median(rel)), "within20": int((rel <= 0.2).sum()), "n_pos": int(ok.sum()), "nominal_se_median": float(np.nanmedian(y * math.sqrt(n))), "ceiling": c7.ek(k),
                                    "meas_mean": float(np.nanmean(y)), "max_landscape_mcse": float(np.nanmax(g(key, "meas_mcse")))}
            rows.append([f"best of {k}", n, f"{c6.fci(ci, '%.3f')} ({mcse:.4f})", f"{np.nanmedian(x):.3f}", f"{np.nanmedian(x) / np.nanmedian(y):.2f}", f"{np.median(rat):.2f}", f"{np.median(rel) * 100:.1f}%", f"{int((rel <= 0.2).sum())} of {int(ok.sum())}",
                         f"{np.nanmedian(y * math.sqrt(n)):.3f}", f"{c7.ek(k):.3f}"])
    c6.md(log, ["Search", "Seeds", "measured median [95%] (MC s.e.)", "formula median", "ratio of medians", "median of ratios", "median relative error", "within 20%", "measured, nominal s.e. units", "ceiling e_k"], rows)
    log(f"\nMonte Carlo s.e. of one landscape's measured value (pooled seed SDs), median / max over landscapes and cells: {np.nanmedian([c['meas_mcse'] for r in L for c in r['cells'].values()]):.4f} / {np.nanmax([c['meas_mcse'] for r in L for c in r['cells'].values()]):.4f}")
    log(f"\n{coll}: inflation in the winner's own units. Own standard error: E[d] / E[se] per landscape (ratio of means), median (quartiles) over landscapes and [95% interval of the median, environments resampled]; flagged = se exactly zero in more than 5% of searches; without flagged = median over the other landscapes; own seed SD: E[d] / E[held-out SD]; shares of searches (median landscape) with the report more than one own s.e. above the truth, and with the truth below the winner's own 95% t-interval.\n")
    rows = []
    for k in KS:
        for n in NS:
            key = f"k{k}_n{n}"
            if n < 2 or not np.isfinite(g(key, "se")).any(): continue
            d = g(key, "meas_raw"); se = g(key, "se"); own = np.where(se > 0, d / np.where(se > 0, se, 1), np.inf); z = g(key, "zero_se"); fl = z > 0.05
            sh = g(key, "s_held"); osd = np.where(sh > 0, d / np.where(sh > 0, sh, 1), np.nan); ci = c7.med_ci(own, env)
            SUM[f"{coll}|own|{key}"] = {"own_se_median": ci, "own_se_quartiles": [float(x) for x in np.percentile(own, [25, 75])], "flagged": int(fl.sum()), "flag25": int((z > 0.25).sum()), "flag50": int((z > 0.5).sum()),
                                        "own_se_median_unflagged": float(np.median(own[~fl])), "own_sd_median": float(np.nanmedian(osd)), "above1_median": float(np.median(g(key, "above1"))), "tmiss_median": float(np.median(g(key, "tmiss")))}
            rows.append([f"best of {k}", n, f"{np.median(own):.3f} ({np.percentile(own, 25):.2f} to {np.percentile(own, 75):.2f}) [{ci[1]:.2f}, {ci[2]:.2f}]", f"{int(fl.sum())} of {len(L)} ({int((z > 0.25).sum())}, {int((z > 0.5).sum())})", f"{np.median(own[~fl]):.3f}", f"{np.nanmedian(osd):.3f}",
                         f"{np.median(g(key, 'above1')) * 100:.0f}%", f"{np.median(g(key, 'tmiss')) * 100:.0f}%"])
    c6.md(log, ["Search", "Seeds", "own standard error: median (quartiles) [95%]", "flagged (> 25%, > 50% of searches)", "median without flagged", "own seed SD", "report > truth + 1 own s.e.", "truth below own 95% t-interval"], rows)


def main():
    tag = sys.argv[1]; colls = sys.argv[2].split(","); workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2; OUT = f"pilots/out/rev7_inflation_{tag}"
    log = c6.Log(OUT + ".log"); log(f"rev7_inflation.py {tag} {colls}; numpy {np.__version__}; workers {workers}; ties uniformly random, seeded, scores rounded to {c6.TIE_REL:g} of the range")
    log("e_k: " + ", ".join(f"k={k}: {c7.ek(k):.4f}" for k in KS) + f". R_MEAS {R_MEAS} (S = 50), N_BATCH {N_BATCH}, N_SPLIT {N_SPLIT}, R_IN {R_IN}, N_SUB {N_SUB}")
    jobs = [(coll, li, name, env, Y) for coll in colls for li, (name, env, Y) in enumerate(c7.load(coll))]
    with Pool(workers) as pool: out = pool.map(one, jobs, chunksize=1)
    RES = {coll: [r for c, r, _ in out if c == coll] for coll in colls}; ARR = {}
    for c, r, a in out:
        for nm, v in a.items(): ARR[f"{c}|{r['name']}|{nm}"] = v
    np.savez_compressed(OUT + ".npz", **ARR); log(f"computed at {c6.time.time() - c6.T0:.0f}s")
    SUM = {}
    for coll in colls: summarise(coll, RES[coll], log, SUM)
    json.dump(c6.jsonable({"settings": {"KS": KS, "NS": NS, "R_MEAS": R_MEAS, "N_BATCH": N_BATCH, "N_SPLIT": N_SPLIT, "R_IN": R_IN, "N_SUB": N_SUB, "tie_rel": c6.TIE_REL, "emax": {k: c7.ek(k) for k in KS}},
                           "per_landscape": RES, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
