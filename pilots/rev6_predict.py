"""Part 1: is the inflation of the winner's score predictable from
statistics of the sweep?

Run:  python -I -B pilots/rev6_predict.py [workers, default 3]
Writes pilots/out/rev6_predict.log and pilots/out/rev6_predict.json.

Collections: RL-1 (42 landscapes, 256 x 10) and RL-2 (19 landscapes, 318 to 512 x 50). Search: best of k in
{4, 8, 16, 64} random configurations on n in {1, 3, 5} seeds. Ties: uniformly at random, seeded (rev6_common).

Seed splits (the original): the S seeds are split into a selection half A and a truth half B (RL-1 5 / 5, every one of
the 252 splits; RL-2 25 / 25, N_OUT random splits). MEASURED inflation = E[winner's mean on its n selection seeds
(drawn from A) - its mean on B], the draw of k configurations integrated out.
  measured, shared seeds   every configuration is scored on the same n seed indices (the design of the original analysis);
  measured, own seeds      every configuration draws its own n of the A seeds.
PREDICTED inflation, with every input estimated from the A half only (disjoint from the truth seeds):
  (a) normal model, reliability only:  e_k * (sw2 / n) / sqrt(sb2 + sw2 / n)  =  e_k * sqrt(1 - R_n) * sqrt(sw2 / n),
      e_k = E[max of k standard normals], sw2 and sb2 the within- and between-configuration variance components of a
      one-way ANOVA of A (sb2 truncated at 0), R_n = sb2 / (sb2 + sw2 / n) the reliability of an n-seed mean.
  (b) the landscape's own configuration means (A-half means, shrunk linearly toward their average so that their
      variance equals sb2) + normal noise with the pooled variance sw2.               [simulated, R_SIM per split]
  (c) the same means + normal noise with each configuration's own A-half variance.    [simulated]
  (d) each configuration's actual A-half values resampled with replacement, n at a time; "truth" = its A-half mean.
      The plain bootstrap: its noise variance is (nA - 1) / nA of the unbiased one and its means are not shrunk.
  (d2) the same residuals around the shrunk means of (b), multiplied by sqrt(nA / (nA - 1)).   [declared with (d)]
PRACTICAL case: one search of k configurations on n >= 3 shared seeds, nothing else known. From that k x n table:
  one-way   pred = e_k * MSW / sqrt(n * max(MSB, MSW))      (the formula of (a) with R_n = 1 - MSW / MSB = 1 - 1 / F)
  two-way   the same with the residual mean square of the configuration x seed table in place of MSW (seed-index
            main effects removed; the natural variant when all configurations share seeds)
  Reported: the mean of the prediction over searches against the measured inflation, and its spread over searches.
  Also the report "naive score minus the one-way prediction" against the naive score (bias, root-mean-square error
  against the B-half truth).
Everything in this docstring was fixed before any rev6 result was seen; what was added afterwards is marked in the log.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import itertools, json, math, sys
from multiprocessing import Pool
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev6_predict"; KS = (4, 8, 16, 64); NS = (1, 3, 5); NB = 12
N_OUT = {"RL-1": None, "RL-2": 240}          # outer splits (None = all 252)
R_IN = {"RL-1": 40, "RL-2": 40}              # per outer split: random selection subsets (RL-2 shared; both, own seeds)
R_SIM = {"RL-1": 40, "RL-2": 40}             # per outer split and model: simulated searches (draw of k integrated out)
R_PR = {"RL-1": 40, "RL-2": 40}              # per outer split: explicit searches for the practical case
MODELS = ("a", "b", "c", "d", "d2")
POSTHOC = ("a2", "a3", "a4", "a5")       # added after the first full run had been seen (see section A5 of the log); a4, a5 after a2, a3 had been seen
EK = {k: c6.emax(k) for k in KS}


def features(Y, rng):
    C, S = Y.shape; tol = c6.TIE_REL * np.ptp(Y); lo, hi = Y.min(), Y.max(); m = Y.mean(1); v = Y.var(1, ddof=1); sd = math.sqrt(v.mean())
    atlo = Y <= lo + tol; athi = Y >= hi - tol; mixed = atlo.any(1) & ~atlo.all(1); top = np.argsort(-m)[: C // 4]
    resid = (Y - m[:, None]) / (sd if sd > 0 else 1.0); vr = []
    for _ in range(40):                                  # top-quarter variance ratio, cross-fit: quarter chosen on one half of the seeds, variance on the other
        p = rng.permutation(S); P, Q = p[: S // 2], p[S // 2:]; tq = np.argsort(-Y[:, P].mean(1))[: C // 4]; vq = Y[:, Q].var(1, ddof=1)
        vr.append(vq[tq].mean() / vq.mean() if vq.mean() > 0 else np.nan)
    a2 = c6.anova2(Y)
    return {"icc": a2["icc_oneway"], "seed_share": a2["seed_share_of_within"], "floor_share_runs": float(atlo.mean()), "ceiling_share_runs": float(athi.mean()),
            "mixed_floor_cfg_share": float(mixed.mean()), "mixed_floor_topq_share": float(mixed[top].mean()), "ceiling_share_topq_runs": float(athi[top].mean()),
            "topq_var_ratio": float(np.nanmean(vr)), "skew_cfg_means": float(stats.skew(m)), "resid_kurtosis": float(stats.kurtosis(resid.ravel())), "resid_skew": float(stats.skew(resid.ravel())),
            "seed_sd": sd, "gap_over_sd": float((np.percentile(m, 95) - np.median(m)) / sd) if sd > 0 else float("nan"), "C": C, "S": S}


def one(args):
    coll, li, name, env, Y = args
    rng = np.random.default_rng([610, li, coll == "RL-2"]); C, S = Y.shape; nA = S // 2; tol = c6.TIE_REL * np.ptp(Y); arC = np.arange(C)
    if N_OUT[coll] is None: splits = [(np.array([x for x in range(S) if x not in B]), np.array(B)) for B in itertools.combinations(range(S), S - nA)]
    else: splits = [(p[:nA], p[nA:]) for p in (rng.permutation(S) for _ in range(N_OUT[coll]))]
    acc = c6.Acc(); pr = {}
    for A, B in splits:
        YA = Y[:, A]; an = c6.anova1(YA); mA = YA.mean(1); vA = YA.var(1, ddof=1); sw2, sb2 = an["sw2"], an["sb2"]
        vm = mA.var(ddof=1); mu = mA.mean() + (math.sqrt(sb2 / vm) if vm > 0 else 0.0) * (mA - mA.mean()); resid = (YA - mA[:, None]) * math.sqrt(nA / (nA - 1))
        acc.add("icc_A", [an["icc"]]); rankA = np.argsort(-mA, kind="stable")
        vx4 = 0.0; vx5 = {k: 0.0 for k in KS}            # POST HOC, cross-fit: best configurations chosen on one part of A, their variance taken from the rest of A
        for _ in range(4):
            pa = rng.permutation(nA); r1 = np.argsort(-YA[:, pa[: nA // 2]].mean(1), kind="stable"); v2 = YA[:, pa[nA // 2:]].var(1, ddof=1); vx4 += v2[r1[: C // 4]].mean() / 4
            for k in KS: vx5[k] += v2[r1[: max(2, C // k)]].mean() / 4
        for n in NS:
            # ---- measured
            if coll == "RL-1": sel = np.array(list(itertools.combinations(A, n)))
            else: sel = A[np.argsort(rng.random((R_IN[coll], nA)), 1)[:, :n]]
            o, _, _ = c6.inflation_kernel(Y, sel, np.tile(B, (len(sel), 1)), KS, rng, tol)
            own = A[np.argsort(rng.random((R_IN[coll], C, nA)), 2)[:, :, :n]]
            oi, _, _ = c6.inflation_kernel(Y, own, np.tile(B, (R_IN[coll], 1)), KS, rng, tol)
            # ---- simulated predictions
            R = R_SIM[coll]; z = rng.standard_normal((R, C))
            eb = math.sqrt(sw2 / n) * z; ec = np.sqrt(vA / n)[None, :] * rng.standard_normal((R, C))
            idx = rng.integers(0, nA, (R, C, n)); ed = YA[arC[None, :, None], idx].mean(2) - mA[None, :]
            idx2 = rng.integers(0, nA, (R, C, n)); ed2 = resid[arC[None, :, None], idx2].mean(2)
            sim = {"b": c6.winner_expect(mu[None, :] + eb, {"d": eb}, KS, rng, tol), "c": c6.winner_expect(mu[None, :] + ec, {"d": ec}, KS, rng, tol),
                   "d": c6.winner_expect(mA[None, :] + ed, {"d": ed}, KS, rng, tol), "d2": c6.winner_expect(mu[None, :] + ed2, {"d": ed2}, KS, rng, tol)}
            for k in KS:      # one row per outer split: per-repetition values (a single value where nothing is random)
                acc.add(("meas", k, n), [o[k]["d"].mean()] if coll == "RL-1" else o[k]["d"]); acc.add(("meas_own", k, n), oi[k]["d"])
                acc.add(("a", k, n), [EK[k] * (sw2 / n) / math.sqrt(sb2 + sw2 / n) if sw2 > 0 else 0.0])
                for tag, ntop in (("a2", C // 4), ("a3", max(2, C // k))):          # POST HOC: the formula of (a) with the noise variance of the best configurations by A-half mean
                    vt = float(vA[rankA[:ntop]].mean()); acc.add((tag, k, n), [EK[k] * (vt / n) / math.sqrt(sb2 + vt / n) if vt > 0 else 0.0])
                for tag, vt in (("a4", vx4), ("a5", vx5[k])): acc.add((tag, k, n), [EK[k] * (vt / n) / math.sqrt(sb2 + vt / n) if vt > 0 else 0.0])
                for mname in ("b", "c", "d", "d2"): acc.add((mname, k, n), sim[mname][k]["d"])
        # ---- practical case: explicit searches of k configurations on n shared seeds
        R = R_PR[coll]; order = np.argsort(rng.random((R, C)), 1)[:, :max(KS)]; selp = A[np.argsort(rng.random((R, nA)), 1)[:, :5]]
        X = Y[order[:, :, None], selp[:, None, :]]; TB = Y[:, B].mean(1)[order]; ar = np.arange(R)
        for n in (3, 5):
            for k in KS:
                Xk = X[:, :k, :n]; mk = Xk.mean(2); msw = Xk.var(2, ddof=1).mean(1); msb = n * mk.var(1, ddof=1)
                cm = Xk.mean(1); g = mk.mean(1); sse = ((Xk - mk[:, :, None] - cm[:, None, :] + g[:, None, None]) ** 2).sum((1, 2)); mse = sse / ((k - 1) * (n - 1))
                with np.errstate(divide="ignore", invalid="ignore"):
                    p1 = np.where(msw > 0, EK[k] * msw / np.sqrt(n * np.maximum(msb, msw)), 0.0); p2 = np.where(mse > 0, EK[k] * mse / np.sqrt(n * np.maximum(msb, mse)), 0.0)
                w = np.argmax(np.round(mk / tol) if tol > 0 else mk, 1)          # first maximum of a uniformly random order = random tie-break
                d = mk[ar, w] - TB[ar, w]
                for a, v in (("p1", p1), ("p2", p2), ("d", d), ("d2", d * d), ("c1", d - p1), ("c1sq", (d - p1) ** 2), ("F_below_1", (msb <= msw).astype(float))): pr.setdefault((a, k, n), []).append(v)

    def mean_se(key):
        """Mean over outer splits and repetitions, and its Monte Carlo s.e. RL-1 (every split enumerated): the error is
        that of the repetitions within splits, so batches are groups of repetition indices, each covering all splits.
        RL-2 (random splits): batches are groups of splits."""
        M = np.stack(acc.d[key])
        if coll == "RL-1":
            if M.shape[1] == 1: return float(M.mean()), 0.0
            b = np.array([x.mean() for x in np.array_split(M.mean(0), 10)]); return float(M.mean()), float(b.std(ddof=1) / math.sqrt(10))
        b = np.array([x.mean() for x in np.array_split(M.mean(1), NB)]); return float(M.mean()), float(b.std(ddof=1) / math.sqrt(NB))
    sd = math.sqrt(Y.var(1, ddof=1).mean()); res = {"name": name, "env": env, "features": features(Y, rng), "icc_A_mean": float(np.mean(acc.d["icc_A"])), "cells": {}, "practical": {}}
    for k in KS:
        for n in NS:
            cell = {}
            for a in ("meas", "meas_own") + MODELS + POSTHOC:
                mv, se = mean_se((a, k, n)); cell[a] = mv / sd; cell[a + "_mcse"] = se / sd
            res["cells"][f"k{k}_n{n}"] = cell
            if n >= 3:
                g = lambda a: np.concatenate(pr[(a, k, n)]); p1, p2, d = g("p1"), g("p2"), g("d"); meas = mean_se(("meas", k, n))[0]
                rat = p1 / meas if meas > 0 else np.full(len(p1), np.nan)
                P1 = np.stack(pr[("p1", k, n)]); bt = np.array([x.mean() for x in (np.array_split(P1.mean(0), NB) if coll == "RL-1" else np.array_split(P1.mean(1), NB))])
                res["practical"][f"k{k}_n{n}"] = {"p1_mean": float(p1.mean() / sd), "p2_mean": float(p2.mean() / sd), "p1_mcse": float(bt.std(ddof=1) / math.sqrt(NB) / sd), "meas_explicit": float(d.mean() / sd),
                                                 "p1_sd_over_searches": float(p1.std(ddof=1) / sd), "ratio_q": [float(x) for x in np.nanpercentile(rat, [10, 25, 50, 75, 90])] if meas > 0 else [float("nan")] * 5,
                                                 "share_within_factor_1.5": float(((rat > 1 / 1.5) & (rat < 1.5)).mean()), "share_within_factor_2": float(((rat > 0.5) & (rat < 2)).mean()),
                                                 "share_F_below_1": float(g("F_below_1").mean()), "naive_bias": float(d.mean() / sd), "naive_rmse": float(math.sqrt(g("d2").mean()) / sd),
                                                 "corrected_bias": float(g("c1").mean() / sd), "corrected_rmse": float(math.sqrt(g("c1sq").mean()) / sd)}
    return coll, res


def fit(pred, meas):
    """measured against predicted across landscapes"""
    x, y = np.asarray(pred, float), np.asarray(meas, float); ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    sl, ic = np.polyfit(x, y, 1); rel = np.abs(x - y) / np.abs(y)
    return {"pearson": float(np.corrcoef(x, y)[0, 1]), "spearman": float(stats.spearmanr(x, y)[0]), "slope": float(sl), "intercept": float(ic), "slope_origin": float((x * y).sum() / (x * x).sum()),
            "med_abs": float(np.median(np.abs(x - y))), "med_rel": float(np.median(rel)), "p90_rel": float(np.percentile(rel, 90)), "med_signed_rel": float(np.median((x - y) / y)),
            "within20": int((rel <= 0.2).sum()), "within33": int((rel <= 1 / 3).sum()), "n": int(len(x))}


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    log = c6.Log(OUT + ".log"); log(f"rev6_predict.py  numpy {np.__version__}; workers {workers}; ties: uniformly random, seeded, scores rounded to {c6.TIE_REL:g} of the range")
    log("e_k = E[max of k standard normals]: " + ", ".join(f"k={k}: {EK[k]:.4f} (Blom approximation {c6.blom(k):.3f})" for k in KS))
    jobs = [(coll, li, name, env, Y) for coll in ("RL-1", "RL-2") for li, (name, env, Y) in enumerate(c6.load(coll))]
    with Pool(workers) as pool: out = pool.map(one, jobs, chunksize=1)
    RES = {"RL-1": [r for c, r in out if c == "RL-1"], "RL-2": [r for c, r in out if c == "RL-2"]}; SUM = {}
    log(f"computed at {c6.time.time() - c6.T0:.0f}s. Outer splits: RL-1 all 252, RL-2 {N_OUT['RL-2']}; per split {R_IN['RL-1']} / {R_IN['RL-2']} selection draws (RL-1 shared seeds: every subset), {R_SIM['RL-1']} simulated searches per model, {R_PR['RL-1']} explicit searches for the practical case.")
    labels = {"a": "(a) normal model, reliability only", "b": "(b) own means, pooled normal noise", "c": "(c) own means, own normal noise", "d": "(d) own values resampled (plain)", "d2": "(d2) own residuals resampled, shrunk means"}
    # ------------------------------------------------------------- 1. measured against predicted, per cell
    for target, ttl in (("meas", "shared seed indices (the original design)"), ("meas_own", "each configuration on its own seeds")):
        for coll in RES:
            L = RES[coll]; env = [r["env"] for r in L]
            log(f"\n## A1. {coll}, measured inflation [{ttl}] against predicted, across {len(L)} landscapes (seed-SD units)\n")
            log("Per cell and model: Pearson r / slope of measured on predicted (least squares with intercept) / median |pred - meas| in seed SDs / median |pred - meas| / meas / landscapes within 20% of measured. Last columns: medians over landscapes.\n")
            rows = []
            for k in KS:
                for n in NS:
                    key = f"k{k}_n{n}"; y = [r["cells"][key][target] for r in L]; row = [f"best of {k}", n, f"{np.median(y):.3f}"]
                    for mname in MODELS:
                        f = fit([r["cells"][key][mname] for r in L], y); SUM[f"{coll}|{target}|{key}|{mname}"] = f
                        row.append(f"{f['pearson']:.2f} / {f['slope']:.2f} / {f['med_abs']:.3f} / {f['med_rel'] * 100:.0f}% / {f['within20']}")
                    row.append(f"{np.median([r['cells'][key]['a'] for r in L]):.3f}")
                    rows.append(row)
            c6.md(log, ["Search", "Seeds", "measured (median)"] + [labels[m] for m in MODELS] + ["(a) predicted (median)"], rows)
            mc = lambda a: np.median([r["cells"][f"k{k}_n{n}"][a + "_mcse"] for r in L for k in KS for n in NS]); mx = lambda a: np.max([r["cells"][f"k{k}_n{n}"][a + "_mcse"] for r in L for k in KS for n in NS])
            log(f"\nMonte Carlo s.e. of one landscape's value, seed SDs, median (max) over landscapes and cells: " + "; ".join(f"{a} {mc(a):.4f} ({mx(a):.4f})" for a in ("meas", "meas_own") + MODELS))
    # ------------------------------------------------------------- 2. pooled over the 12 cells, with intervals
    log("\n## A2. All 12 cells pooled: median over landscapes of the landscape's median |pred - meas| / meas over cells [95% interval, environments resampled]; and of the signed relative error (pred - meas) / meas\n")
    rows = []
    for coll in RES:
        L = RES[coll]; env = [r["env"] for r in L]
        for target in ("meas", "meas_own"):
            row = [coll, "shared" if target == "meas" else "own seeds"]
            for mname in MODELS:
                rel = np.array([[(r["cells"][f"k{k}_n{n}"][mname] - r["cells"][f"k{k}_n{n}"][target]) / r["cells"][f"k{k}_n{n}"][target] for k in KS for n in NS] for r in L])
                a = c6.cboot(np.median(np.abs(rel), 1), env); s = c6.cboot(np.median(rel, 1), env); SUM[f"{coll}|{target}|pooled|{mname}"] = {"abs_rel": a, "signed_rel": s}
                row.append(f"{a[0] * 100:.0f}% [{a[1] * 100:.0f}, {a[2] * 100:.0f}]; signed {s[0] * 100:+.0f}% [{s[1] * 100:+.0f}, {s[2] * 100:+.0f}]")
            rows.append(row)
    c6.md(log, ["Collection", "Measured under"] + [labels[m] for m in MODELS], rows)
    # ------------------------------------------------------------- 3. per landscape, one cell, and which are badly predicted
    for coll in RES:
        L = RES[coll]
        log(f"\n## A3. {coll} per landscape, best of 16 on 3 seeds (seed SDs): measured shared / own; predictions; landscape features. BAD = (a) off by more than 25% of the measured (shared) value in this cell.\n")
        rows = []
        for r in sorted(L, key=lambda r: -(abs(r["cells"]["k16_n3"]["a"] / r["cells"]["k16_n3"]["meas"] - 1))):
            c = r["cells"]["k16_n3"]; f = r["features"]; rel = c["a"] / c["meas"] - 1
            rows.append([r["name"], f"{c['meas']:.3f}", f"{c['meas_own']:.3f}"] + [f"{c[m]:.3f}" for m in MODELS] + [f"{rel * 100:+.0f}%" + (" BAD" if abs(rel) > 0.25 else ""),
                        f"{f['icc']:.2f}", f"{f['floor_share_runs']:.2f}", f"{f['ceiling_share_runs']:.2f}", f"{f['ceiling_share_topq_runs']:.2f}", f"{f['mixed_floor_topq_share']:.2f}", f"{f['topq_var_ratio']:.2f}", f"{f['skew_cfg_means']:+.2f}", f"{f['resid_kurtosis']:.1f}", f"{f['seed_share'] * 100:.1f}%"])
        c6.md(log, ["Landscape", "meas", "meas own", "(a)", "(b)", "(c)", "(d)", "(d2)", "(a) error", "ICC", "runs at lowest value", "runs at highest value", "top-quarter runs at highest", "top-quarter cfgs mixing lowest and other values", "top-quarter variance / pooled", "skew of cfg means", "residual kurtosis", "seed-index share"], rows)
        bad = [r["name"] for r in L if abs(r["cells"]["k16_n3"]["a"] / r["cells"]["k16_n3"]["meas"] - 1) > 0.25]; SUM[f"{coll}|bad_a_k16_n3"] = bad
        log(f"\n{coll}: {len(bad)} of {len(L)} landscapes BAD for (a) at best of 16 on 3; over-predicted {sum(r['cells']['k16_n3']['a'] > r['cells']['k16_n3']['meas'] for r in L if r['name'] in bad)}, under-predicted {sum(r['cells']['k16_n3']['a'] < r['cells']['k16_n3']['meas'] for r in L if r['name'] in bad)}.")
        nb = {m: sum(abs(r["cells"]["k16_n3"][m] / r["cells"]["k16_n3"]["meas"] - 1) > 0.25 for r in L) for m in MODELS}; log("   landscapes off by more than 25% in that cell, by model: " + ", ".join(f"{labels[m]} {v}" for m, v in nb.items()))
        log(f"   Spearman correlation across landscapes between log((a) / measured) [best of 16 on 3] and features:")
        lr = np.log([r["cells"]["k16_n3"]["a"] / r["cells"]["k16_n3"]["meas"] for r in L])
        for ft in ("icc", "floor_share_runs", "ceiling_share_runs", "ceiling_share_topq_runs", "mixed_floor_cfg_share", "mixed_floor_topq_share", "topq_var_ratio", "skew_cfg_means", "resid_kurtosis", "resid_skew", "seed_share", "gap_over_sd"):
            x = np.array([r["features"][ft] for r in L]); rho, p = stats.spearmanr(x, lr); SUM[f"{coll}|feature|{ft}"] = [float(rho), float(p)]
            log(f"      {ft:28s} {rho:+.2f} (p = {p:.3f}, unadjusted)")
        log("   which step of the ladder removes the error: median over landscapes of |pred - meas| / meas at best of 16 on 3, BAD landscapes only / the others: "
            + "; ".join(f"{m} {np.median([abs(r['cells']['k16_n3'][m] / r['cells']['k16_n3']['meas'] - 1) for r in L if r['name'] in bad]) * 100 if bad else float('nan'):.0f}% / {np.median([abs(r['cells']['k16_n3'][m] / r['cells']['k16_n3']['meas'] - 1) for r in L if r['name'] not in bad]) * 100:.0f}%" for m in MODELS))
    # ------------------------------------------------------------- 5 and 6: added after the first full run had been seen
    log("\n## A5 (POST HOC, added after the first full run was seen). The formula of (a) with the pooled noise variance replaced by the mean A-half variance of the best configurations by A-half mean: (a2) the best quarter; (a3) the best C / k (at least 2). Then, added after (a2) and (a3) had been seen: (a4) and (a5), the same two with cross-fitting inside A (best configurations chosen on a random half of the A seeds, variance from the other A seeds, mean of 4 random halvings; RL-1: 2 and 3 seeds, RL-2: 12 and 13).\n")
    log("Cells as in A1 (measured under shared seeds): Pearson r / slope / median |pred - meas| / meas / landscapes within 20%.\n")
    rows = []
    for k in KS:
        for n in NS:
            key = f"k{k}_n{n}"; row = [f"best of {k}", n]
            for coll in RES:
                L = RES[coll]; y = [r["cells"][key]["meas"] for r in L]
                for mname in ("a",) + POSTHOC:
                    f = fit([r["cells"][key][mname] for r in L], y); SUM[f"{coll}|meas|{key}|{mname}"] = f; row.append(f"{f['pearson']:.2f} / {f['slope']:.2f} / {f['med_rel'] * 100:.0f}% / {f['within20']}")
            rows.append(row)
    c6.md(log, ["Search", "Seeds"] + [f"{coll} ({m})" for coll in RES for m in ("a",) + POSTHOC], rows)
    for coll in RES:
        L = RES[coll]; env = [r["env"] for r in L]; row = []
        for mname in ("a",) + POSTHOC:
            rel = np.array([[(r["cells"][f"k{k}_n{n}"][mname] - r["cells"][f"k{k}_n{n}"]["meas"]) / r["cells"][f"k{k}_n{n}"]["meas"] for k in KS for n in NS] for r in L])
            a = c6.cboot(np.median(np.abs(rel), 1), env); SUM[f"{coll}|meas|pooled|{mname}"] = {"abs_rel": a, "signed_rel": c6.cboot(np.median(rel, 1), env)}; row.append(f"{mname} {a[0] * 100:.0f}% [{a[1] * 100:.0f}, {a[2] * 100:.0f}]")
        log(f"{coll}, 12 cells pooled, median over landscapes of the landscape's median relative error [environments resampled]: " + "; ".join(row))
    log("\n## A6 (POST HOC). Collection level: median over landscapes of the prediction divided by the median over landscapes of the measured inflation (shared seeds); in brackets the median over landscapes of pred / meas\n")
    rows = []
    for k in KS:
        for n in NS:
            key = f"k{k}_n{n}"; row = [f"best of {k}", n]
            for coll in RES:
                L = RES[coll]; ym = np.median([r["cells"][key]["meas"] for r in L])
                for mname in ("a", "c", "d", "d2"):
                    x = np.array([r["cells"][key][mname] for r in L]); yy = np.array([r["cells"][key]["meas"] for r in L]); SUM[f"{coll}|collection_ratio|{key}|{mname}"] = [float(np.median(x) / ym), float(np.median(x / yy))]
                    row.append(f"{np.median(x) / ym:.2f} ({np.median(x / yy):.2f})")
            rows.append(row)
    c6.md(log, ["Search", "Seeds"] + [f"{coll} ({m})" for coll in RES for m in ("a", "c", "d", "d2")], rows)
    for coll in RES:
        L = RES[coll]; rat = np.array([[r["cells"][f"k{k}_n{n}"]["a"] / r["cells"][f"k{k}_n{n}"]["meas"] for k in KS for n in NS] for r in L]); kk = [(k, n) for k in KS for n in NS]
        sel = [i for i, (k, n) in enumerate(kk) if k <= 16 and n >= 3]; r6 = rat[:, sel]
        log(f"{coll}: (a) / measured per landscape, the six cells with k <= 16 and n >= 3: 10th, 25th, 50th, 75th, 90th percentile over landscapes and cells " + " / ".join(f"{x:.2f}" for x in np.percentile(r6, [10, 25, 50, 75, 90]))
            + f"; share within a factor 1.25: {np.mean((r6 > 0.8) & (r6 < 1.25)):.2f}; within a factor 2: {np.mean((r6 > 0.5) & (r6 < 2)):.2f}; all 12 cells: within a factor 2 {np.mean((rat > 0.5) & (rat < 2)):.2f}")
        SUM[f"{coll}|a_ratio_six_cells"] = {"pct_10_25_50_75_90": np.percentile(r6, [10, 25, 50, 75, 90]).tolist(), "within_1.25": float(np.mean((r6 > 0.8) & (r6 < 1.25))), "within_2": float(np.mean((r6 > 0.5) & (r6 < 2)))}
    # ------------------------------------------------------------- 4. practical case
    for coll in RES:
        L = RES[coll]
        log(f"\n## A4. {coll}, practical case: the formula with reliability estimated from the k x n search runs alone (one-way: MSW; two-way: residual mean square), seed SDs\n")
        log("mean prediction over searches against measured: Pearson r / slope / median relative error across landscapes. Spread: within one landscape, the 10th, 50th and 90th percentile of (one search's prediction / measured inflation), medians over landscapes; share of searches within a factor 1.5 and 2 of the measured value; share of searches with F < 1 (prediction at the ceiling e_k SE).\n")
        rows = []
        for k in KS:
            for n in (3, 5):
                key = f"k{k}_n{n}"; y = [r["cells"][key]["meas"] for r in L]; f1 = fit([r["practical"][key]["p1_mean"] for r in L], y); f2 = fit([r["practical"][key]["p2_mean"] for r in L], y)
                P = [r["practical"][key] for r in L]; q = np.nanmedian(np.array([p["ratio_q"] for p in P]), 0); SUM[f"{coll}|practical|{key}"] = {"oneway": f1, "twoway": f2, "ratio_q_median": q.tolist()}
                rows.append([f"best of {k}", n, f"{np.median(y):.3f}", f"{np.median([p['p1_mean'] for p in P]):.3f}", f"{f1['pearson']:.2f} / {f1['slope']:.2f} / {f1['med_rel'] * 100:.0f}% (signed {f1['med_signed_rel'] * 100:+.0f}%)",
                             f"{f2['pearson']:.2f} / {f2['slope']:.2f} / {f2['med_rel'] * 100:.0f}% (signed {f2['med_signed_rel'] * 100:+.0f}%)", f"{q[0]:.2f} / {q[2]:.2f} / {q[4]:.2f}",
                             f"{np.median([p['share_within_factor_1.5'] for p in P]):.2f} / {np.median([p['share_within_factor_2'] for p in P]):.2f}", f"{np.median([p['share_F_below_1'] for p in P]):.2f}",
                             f"{np.median([p['naive_bias'] for p in P]):+.3f} / {np.median([p['naive_rmse'] for p in P]):.3f}", f"{np.median([p['corrected_bias'] for p in P]):+.3f} / {np.median([p['corrected_rmse'] for p in P]):.3f}",
                             f"{sum(p['corrected_rmse'] < p['naive_rmse'] for p in P)} of {len(P)}"])
        c6.md(log, ["Search", "Seeds", "measured (median)", "one-way prediction, mean over searches (median)", "one-way: r / slope / rel. error", "two-way: r / slope / rel. error", "one search / measured: 10th / 50th / 90th pct", "searches within x1.5 / x2", "searches with F < 1",
                    "naive report: bias / RMSE", "naive minus prediction: bias / RMSE", "landscapes where the corrected report has lower RMSE"], rows)
        log(f"Monte Carlo s.e. of one landscape's mean prediction, seed SDs: median {np.median([p['p1_mcse'] for r in L for p in r['practical'].values()]):.4f}, max {np.max([p['p1_mcse'] for r in L for p in r['practical'].values()]):.4f}. "
            f"RMSE here is against the mean of the truth half ({'5' if coll == 'RL-1' else '25'} seeds) and includes its noise, equally for both reports.")
    json.dump(c6.jsonable({"settings": {"N_OUT": N_OUT, "R_IN": R_IN, "R_SIM": R_SIM, "R_PR": R_PR, "tie_rel": c6.TIE_REL, "emax": EK}, "per_landscape": RES, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
