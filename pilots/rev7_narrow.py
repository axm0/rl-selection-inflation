"""narrowed search pools (a stand-in for a practitioner's tuned range).

Run:  python -I -B pilots/rev7_narrow.py [workers, default 2]
Writes pilots/out/rev7_narrow.log and pilots/out/rev7_narrow.json.

Per landscape and pool draw j (J draws): a random set P of pool seeds (RL-1: 4 of 10; RL-2: 10 of 50) ranks the
configurations by their P-seed mean (ties at random). Pools: 'all' (every configuration), 'half' (best C // 2) and
'quarter' (best C // 4). EVERYTHING below uses only the other seeds ("rest": 6 on RL-1, 40 on RL-2), so the seeds that
chose the pool are disjoint from selection, model-input and truth seeds. The 'all' pool on the same rest seeds is the
reference.
  inflation   best of k in {4, 8, 16} configurations drawn from the pool, on n seeds (RL-1: 1, 2, 3; RL-2: 1, 2, 3, 5);
              selection subsets of the rest seeds (RL-1: every subset; RL-2: R_M random ones per draw), truth = all
              remaining rest seeds (rev7_common.measure). Units: the pool's own pooled seed SD on the rest seeds; the
              pool's nominal standard error (that SD / sqrt(n)), whose ceiling is e_k; the winner's own standard error
              (ratio of means over searches and draws); raw return relative to the 'all' pool.
  formula     e_k (sw2 / n) / sqrt(sb2 + sw2 / n) with the pool's variance components from a half of the rest seeds
              (RL-1: every 3 / 3 split; RL-2: 4 random 20 / 20 splits), mean over splits.
  seed cost   at budgets of 15 and 30 runs inside the pool: n seeds per configuration against one (rev7_seedcost.
              cost_reps; selection side = half of the rest seeds, truth = the other half), in the pool's pooled seed SD
              and in percentile rank within the pool, with the order-statistics bracket (os_lo, os_hi).
Per landscape a quantity is the mean over the J draws; its Monte Carlo s.e. is the SD over draws / sqrt(J).
Ties: uniformly at random, seeded; the draw of k integrated out.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import itertools, json, math, sys, zlib
from multiprocessing import Pool
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6
import rev7_common as c7
from rev7_seedcost import cost_reps

OUT = "pilots/out/rev7_narrow"; KS = (4, 8, 16); POOLS = (("all", 1), ("half", 2), ("quarter", 4)); BUD = (15, 30)
CFG = {"RL-1": {"nP": 4, "J": 24, "ns": (1, 2, 3), "R_M": 0, "R_C": 150}, "RL-2": {"nP": 10, "J": 12, "ns": (1, 2, 3, 5), "R_M": 1000, "R_C": 200}}


def one(args):
    coll, li, name, env, Y = args
    cfg = CFG[coll]; rng = np.random.default_rng([740, li, zlib.crc32(coll.encode())]); C, S = Y.shape; tol = c6.TIE_REL * np.ptp(Y); ns = cfg["ns"]; draws = []
    for j in range(cfg["J"]):
        perm = rng.permutation(S); P, rest = perm[: cfg["nP"]], perm[cfg["nP"]:]; rank = np.lexsort((rng.random(C), -Y[:, P].mean(1))); rec = {}
        for pname, q in POOLS:
            Yp = Y[rank[: C // q]][:, rest]; Cp, Sr = Yp.shape; an = c6.anova1(Yp); sdp = math.sqrt(an["sw2"]); rec[f"{pname}|sd"] = sdp; rec[f"{pname}|icc"] = an["icc"] if np.isfinite(an["icc"]) else np.nan
            for n in ns:
                sel, _ = c7.subsets(Sr, n, rng, 300, cfg["R_M"]); o = c7.measure(Yp, sel, KS, rng, tol)
                for k in KS:
                    rec[f"{pname}|d|k{k}_n{n}"] = float(o[k]["d"].mean())
                    if n > 1: rec[f"{pname}|se|k{k}_n{n}"] = float(o[k]["se"].mean()); rec[f"{pname}|zero|k{k}_n{n}"] = float(o[k]["zero_se"].mean())
            nA = Sr // 2
            splits = [np.array(A) for A in itertools.combinations(range(Sr), nA)] if math.comb(Sr, nA) <= 20 else [rng.permutation(Sr)[:nA] for _ in range(4)]
            fs = [c7.formula(Yp[:, A], KS, ns)[0] for A in splits]
            for k in KS:
                for n in ns: rec[f"{pname}|f|k{k}_n{n}"] = float(np.mean([f[(k, n)] for f in fs]))
            V = cost_reps(Yp, Sr // 2, ns, BUD, cfg["R_C"], rng, sdp if sdp > 0 else 1.0)
            for u in ("sd", "rank"):
                for B in BUD:
                    for n in ns:
                        if n == 1: continue
                        k = B // n
                        rec[f"{pname}|cost|{u}|n{n}|B{B}"] = float(np.nanmean(V[(u, n, k)] - V[(u, 1, B)])); rec[f"{pname}|os_hi|{u}|n{n}|B{B}"] = float(np.nanmean(V[(u, "hi", k)] - V[(u, "hi", B)]))
                        rec[f"{pname}|os_lo|{u}|n{n}|B{B}"] = float(np.nanmean(V[(u, "lo", k)] - V[(u, "lo", B)]))
        draws.append(rec)
    keys = draws[0].keys(); M = {a: np.array([d[a] for d in draws], float) for a in keys}; J = cfg["J"]
    mean = {a: float(np.nanmean(v)) for a, v in M.items()}; se = {a: float(np.nanstd(v, ddof=1) / math.sqrt(J)) for a, v in M.items()}
    res = {"name": name, "env": env, "C": C, "S": S, "mean": mean, "se": se, "derived": {}}; D = res["derived"]
    for pname, _ in POOLS:
        sd = M[f"{pname}|sd"]; D[f"{pname}|sd"] = mean[f"{pname}|sd"]; D[f"{pname}|icc"] = mean[f"{pname}|icc"]; D[f"{pname}|zero_sd_draws"] = int((sd <= 0).sum())
        for k in KS:
            for n in ns:
                key = f"k{k}_n{n}"; d = M[f"{pname}|d|{key}"]; r = np.where(sd > 0, d / np.where(sd > 0, sd, 1.0), np.nan)
                D[f"{pname}|infl_sd|{key}"] = float(np.nanmean(r)) if np.isfinite(r).any() else float("nan"); D[f"{pname}|infl_sd_se|{key}"] = float(np.nanstd(r, ddof=1) / math.sqrt(np.isfinite(r).sum())) if np.isfinite(r).sum() > 1 else float("nan")
                D[f"{pname}|share_ceiling|{key}"] = D[f"{pname}|infl_sd|{key}"] * math.sqrt(n) / c7.ek(k)
                D[f"{pname}|raw_over_all|{key}"] = float(d.mean() / M[f"all|d|{key}"].mean()) if M[f"all|d|{key}"].mean() > 0 else float("nan")
                D[f"{pname}|formula_over_meas|{key}"] = float(M[f"{pname}|f|{key}"].mean() / d.mean()) if d.mean() > 0 else float("nan")
                D[f"{pname}|formula_sd|{key}"] = float(np.nanmean(np.where(sd > 0, M[f"{pname}|f|{key}"] / np.where(sd > 0, sd, 1.0), np.nan))) if (sd > 0).any() else float("nan")
                if n > 1:
                    s = M[f"{pname}|se|{key}"].mean(); D[f"{pname}|own_se|{key}"] = float(d.mean() / s) if s > 0 else float("inf"); D[f"{pname}|zero|{key}"] = mean[f"{pname}|zero|{key}"]
    return coll, res


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    log = c6.Log(OUT + ".log"); log(f"rev7_narrow.py  numpy {np.__version__}; workers {workers}; settings {CFG}")
    jobs = [(coll, li, name, env, Y) for coll in ("RL-1", "RL-2") for li, (name, env, Y) in enumerate(c7.load(coll))]
    with Pool(workers) as pool: out = pool.map(one, jobs, chunksize=1)
    RES = {coll: [r for c, r in out if c == coll] for coll in ("RL-1", "RL-2")}; SUM = {}; log(f"computed at {c6.time.time() - c6.T0:.0f}s")
    for coll in RES:
        L = RES[coll]; env = [r["env"] for r in L]; ns = CFG[coll]["ns"]; g = lambda a: np.array([r["derived"].get(a, np.nan) for r in L], float); gm = lambda a: np.array([r["mean"].get(a, np.nan) for r in L], float); gse = lambda a: np.array([r["se"].get(a, np.nan) for r in L], float)
        log(f"\n## {coll}: pools chosen on {CFG[coll]['nP']} separate seeds, {CFG[coll]['J']} pool draws per landscape; everything measured on the other {L[0]['S'] - CFG[coll]['nP']} seeds\n")
        log("Pool: reliability of one run inside the pool (median over landscapes) and the pool's pooled seed SD relative to the 'all' pool (median): " +
            "; ".join(f"{p}: reliability {np.nanmedian(g(p + '|icc')):.2f}, seed SD ratio {np.nanmedian(g(p + '|sd') / g('all|sd')):.2f}, landscapes with a zero-variance pool in some draw {int((g(p + '|zero_sd_draws') > 0).sum())}" for p, _ in POOLS))
        log("\nInflation: median over landscapes [95% interval, environments resampled] in the pool's own pooled seed SD; as a share of the ceiling e_k nominal standard errors; raw inflation relative to the 'all' pool; own standard error (ratio of means) and flagged landscapes (own s.e. zero in more than 5% of searches); formula: ratio of collection medians and median relative error per landscape.\n")
        rows = []
        for k in KS:
            for n in ns:
                key = f"k{k}_n{n}"
                for p, _ in POOLS:
                    y = g(f"{p}|infl_sd|{key}"); ci = c7.med_ci(y, env); sc = c7.med_ci(g(f"{p}|share_ceiling|{key}"), env); ro = c7.med_ci(g(f"{p}|raw_over_all|{key}"), env); f = g(f"{p}|formula_sd|{key}")
                    ok = np.isfinite(y) & (y > 0) & np.isfinite(f); rel = np.abs(f[ok] - y[ok]) / y[ok]
                    S_ = {"infl_sd_median": ci, "share_ceiling_median": sc, "raw_over_all_median": ro, "formula_ratio_of_medians": float(np.nanmedian(f) / np.nanmedian(y)), "formula_med_rel_err": float(np.median(rel)),
                          "mcse_landscape_median": float(np.nanmedian(g(f"{p}|infl_sd_se|{key}"))), "mcse_landscape_max": float(np.nanmax(g(f"{p}|infl_sd_se|{key}"))), "n_landscapes": int(np.isfinite(y).sum())}
                    own = ""
                    if n > 1:
                        o = g(f"{p}|own_se|{key}"); z = g(f"{p}|zero|{key}"); oc = c7.med_ci(np.where(np.isfinite(o), o, 1e9), env); S_.update({"own_se_median": oc, "flagged": int((z > 0.05).sum()), "own_se_median_unflagged": float(np.median(o[z <= 0.05]))})
                        own = f"{oc[0]:.2f} [{oc[1]:.2f}, {oc[2]:.2f}]; flagged {int((z > 0.05).sum())}; unflagged {np.median(o[z <= 0.05]):.2f}"
                    SUM[f"{coll}|{p}|{key}"] = S_
                    rows.append([f"best of {k}", n, p, c6.fci(ci, "%.3f"), c6.fci(sc, "%.2f"), c6.fci(ro, "%.2f") if p != "all" else "1", own, f"{S_['formula_ratio_of_medians']:.2f} / {S_['formula_med_rel_err'] * 100:.0f}%", f"{S_['mcse_landscape_median']:.4f} / {S_['mcse_landscape_max']:.4f}"])
        c6.md(log, ["Search", "Seeds", "Pool", "inflation, pool seed SDs", "share of the ceiling", "raw inflation / 'all' pool", "own s.e.: median [95%]; flagged; median without flagged", "formula: ratio of medians / median rel. error", "MC s.e. of a landscape: median / max"], rows)
        # paired contrasts narrowed minus all, per landscape
        log("\nPaired contrasts per landscape (narrowed pool minus the 'all' pool), median [95% interval] and landscapes in which the narrowed pool has the larger value:\n"); rows = []
        for k in KS:
            for n in ns:
                key = f"k{k}_n{n}"
                for p in ("half", "quarter"):
                    row = [f"best of {k}", n, p]
                    for a in ("infl_sd", "share_ceiling") + (("own_se",) if n > 1 else ()):
                        d = g(f"{p}|{a}|{key}") - g(f"all|{a}|{key}"); d = np.where(np.isfinite(d), d, np.nan); ci = c7.med_ci(d, env); SUM[f"{coll}|contrast|{p}|{a}|{key}"] = {"median": ci, "n_larger": int((d > 0).sum()), "n": int(np.isfinite(d).sum())}
                        row.append(f"{c6.fci(ci, '%+.3f')}; {int((d > 0).sum())} of {int(np.isfinite(d).sum())}")
                    rows.append(row + ([""] if n == 1 else []))
        c6.md(log, ["Search", "Seeds", "Pool", "inflation, pool seed SDs", "share of the ceiling", "own standard error"], rows)
        log(f"\n{coll}: cost of n seeds per configuration against one seed INSIDE the pool at equal budget (negative = n seeds select worse). Mean over landscapes [95% interval] (median); n seeds better in x landscapes; order-statistics bracket (os_lo, os_hi means).\n"); rows = []
        for u, un in (("sd", "pool seed SDs"), ("rank", "percentile rank in the pool")):
            for B in BUD:
                for n in ns:
                    if n == 1: continue
                    for p, _ in POOLS:
                        c = gm(f"{p}|cost|{u}|n{n}|B{B}"); ci = c7.mean_ci(c, env); ol = np.nanmean(gm(f"{p}|os_lo|{u}|n{n}|B{B}")); oh = np.nanmean(gm(f"{p}|os_hi|{u}|n{n}|B{B}")); mc = float(np.sqrt(np.nansum(gse(f"{p}|cost|{u}|n{n}|B{B}") ** 2)) / len(L))
                        SUM[f"{coll}|cost|{p}|{u}|n{n}|B{B}"] = {"mean": ci, "median": float(np.nanmedian(c)), "n_better": int((c > 0).sum()), "os_lo_mean": float(ol), "os_hi_mean": float(oh), "mcse_of_mean": mc}
                        rows.append([un, B, n, p, f"{c6.fci(ci, '%+.3f')} ({np.nanmedian(c):+.3f})", f"{int((c > 0).sum())} of {len(L)}", f"{ol:+.3f} / {oh:+.3f}", f"{mc:.4f}"])
        c6.md(log, ["Unit", "Budget", "Seeds n", "Pool", "cost: mean [95%] (median)", "n seeds better", "order-statistics part: os_lo / os_hi", "MC s.e. of the mean"], rows)
    json.dump(c6.jsonable({"settings": CFG, "per_landscape": RES, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
