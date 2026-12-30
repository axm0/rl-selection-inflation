"""The reporting section in one consistent run, and
its intervals under resampling of environments.

Run:  python -I -B pilots/rev6_reporting.py [workers, default 3]
Writes pilots/out/rev6_reporting.log and pilots/out/rev6_reporting.json.

ONE protocol for every table (RL-2, 19 landscapes in 10 environments):
  seeds   each repetition permutes the 50 seeds: 20 non-truth seeds, 30 TRUTH seeds (one truth size everywhere).
          All configurations share the permutation (the design of the original analysis). A search on n seeds uses the first n of
          the 20; the winner's m fresh seeds are the next m; the interval "without selection" is computed on n fresh
          seeds (the next n). n + m <= 20.
  search  best of k configurations by n-seed mean; the draw of k configurations is integrated out exactly.
  ties    ONE rule: uniformly at random with a seeded generator (rev6_common.tie_order).
  reps    N_BLK blocks of R_BLK seed permutations per landscape; Monte Carlo s.e. from the blocks.
  reports naive = the winner's mean on its n selection seeds; fresh = its mean on m fresh seeds; pooled = all n + m.
  errors  against the 30-seed truth mean of the winner (they include the truth's own noise, which is reported).
  units   gap     per-repetition (95th percentile - median) of the 30-seed truth means, as the original Table 4;
          pooled  the landscape's pooled seed SD (all configurations, all seeds), the original Table 3b unit;
          (i)     the winner's own seed SD on the truth seeds, E[s_truth] over searches (analysis B, unit (i));
          (ii)    the standard error a practitioner computes from the winner's n selection seeds, E[s_sel] / sqrt(n)
                  (analysis B, unit (ii)).
  wins    per pair of reports, the number of landscapes in which the first has the lower root-mean-square error
          (raw units, so no scale enters), with exact Clopper-Pearson 95% intervals, which treat the 19 landscapes
          as independent (they are not: see E).
  normal  the same code on normal data: for every landscape and block, a synthetic landscape of the same size with
          normal configuration means and normal constant noise at the landscape's reliability (one-way intraclass
          correlation over all 50 seeds).
Equal cost (the original contrast and an alternative): allocations (k, n, m) with k n + m
runs: 43 runs (16, 2, 11) against (8, 5, 3) [the original] and against (8, 4, 11) [equal m]; 55 runs (16, 3, 7) against
(8, 6, 7) [the alternative] and against (8, 5, 15). The original 95-run contrast needs n + m = 35 non-truth seeds and
cannot be run with a 30-seed truth.
E: intervals for the D summaries under resampling of landscapes (19), of environments (10; the original scheme) and of
domains (3), a Student-t interval over environment means, sign counts by environment; effective number of
independent landscapes from (1) the cluster sizes, (2) the intraclass correlation within environments of each D
statistic, (3) the correlation of configuration means between landscapes that share configurations.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, math, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev6_reporting"; KS = (4, 8, 16); NS = (2, 3, 4, 5, 6); MS = (3, 5, 7, 10, 11, 15); N_BLK = 40; R_BLK = 250; NPOOL = 20
MAIN_N = (3, 5); MAIN_M = (3, 5, 10, 15); E_CELLS = ((4, 3), (8, 5), (16, 3), (16, 5))      # cells carried into the interval comparison of E
if len(sys.argv) > 3 and sys.argv[2] == "--smoke": N_BLK, OUT = 3, sys.argv[3]              # quick check of the code path; not the reported run
EQ = [("43 runs: (16, 2, 11) vs (8, 5, 3), the draft's item 5", (16, 2, 11), (8, 5, 3)), ("43 runs: (16, 2, 11) vs (8, 4, 11), equal m", (16, 2, 11), (8, 4, 11)),
      ("55 runs: (16, 3, 7) vs (8, 6, 7), equal m", (16, 3, 7), (8, 6, 7)), ("55 runs: (16, 3, 7) vs (8, 5, 15)", (16, 3, 7), (8, 5, 15))]


def run(Y, rng, synth_icc=None):
    C, S = Y.shape; acc = {}
    for _ in range(N_BLK):
        if synth_icc is not None:
            Yb = math.sqrt(synth_icc) * rng.standard_normal((C, 1)) + math.sqrt(1 - synth_icc) * rng.standard_normal((C, S))
        else: Yb = Y
        tol = c6.TIE_REL * np.ptp(Yb); o, gap = c6.report_kernel(c6.shared_block(Yb, R_BLK, rng), KS, NS, MS, rng, tol, npool=NPOOL)
        for key, d in o.items():
            for a, v in d.items(): acc.setdefault(key + (a,), []).append(v.mean())
        acc.setdefault("gap", []).append(gap.mean()); acc.setdefault("pooled_sd", []).append(math.sqrt(Yb.var(1, ddof=1).mean()))
    return {k: np.array(v) for k, v in acc.items()}


def digest(acc):
    """Block means -> per-landscape numbers with Monte Carlo s.e."""
    se = lambda b: float(np.std(b, ddof=1) / math.sqrt(len(b))); out = {"gap": float(acc["gap"].mean()), "pooled_sd": float(acc["pooled_sd"].mean()), "cells": {}}
    for k in KS:
        for n in NS:
            g = lambda a: acc[(k, n, a)]; c = {}
            U = {"pooled": acc["pooled_sd"].mean(), "i": g("s_truth").mean(), "ii": g("s_sel").mean() / math.sqrt(n)}
            c["unit_pooled"], c["unit_i"], c["unit_ii"] = (float(U[u]) for u in ("pooled", "i", "ii")); c["zero_se_share"] = float(g("z_sel").mean())
            c["truthnoise_raw"] = float(math.sqrt(g("tnoise").mean())); c["truthnoise_gap"] = float(math.sqrt(g("tnoise_g").mean()))
            reps = ["naive"] + [f"fresh{m}" for m in MS if n + m <= NPOOL] + [f"pool{m}" for m in MS if n + m <= NPOOL]
            for r in reps:
                c[f"bias_{r}_raw"] = float(g(f"e_{r}").mean()); c[f"bias_{r}_raw_se"] = se(g(f"e_{r}")); c[f"rmse_{r}_raw"] = float(math.sqrt(g(f"q_{r}").mean())); c[f"rmse_{r}_raw_se"] = se(np.sqrt(g(f"q_{r}")))
                c[f"bias_{r}_gap"] = float(g(f"b_{r}_g").mean()); c[f"rmse_{r}_gap"] = float(math.sqrt(g(f"q_{r}_g").mean())); c[f"rmse_{r}_gap_se"] = se(np.sqrt(g(f"q_{r}_g")))
            for i, a in enumerate(reps):                 # paired differences of RMSE (raw), with Monte Carlo s.e. from blocks
                for b in reps[i + 1:]:
                    d = np.sqrt(g(f"q_{a}")) - np.sqrt(g(f"q_{b}")); c[f"d_{a}_{b}"] = float(math.sqrt(g(f"q_{a}").mean()) - math.sqrt(g(f"q_{b}").mean())); c[f"d_{a}_{b}_se"] = se(d)
                    dg = np.sqrt(g(f"q_{a}_g")) - np.sqrt(g(f"q_{b}_g")); c[f"dg_{a}_{b}"] = float(math.sqrt(g(f"q_{a}_g").mean()) - math.sqrt(g(f"q_{b}_g").mean()))
            for a in ["c_sel", "c_unsel", "z_sel", "z_unsel", "hw_sel", "hw_unsel", "quality", "rank", "truth"] + [f"c_fresh{m}" for m in MS if n + m <= NPOOL] + [f"c_pool{m}" for m in MS if n + m <= NPOOL]:
                if (k, n, a) in acc: c[a] = float(g(a).mean()); c[a + "_se"] = se(g(a))
            if (k, n, "c_unsel") in acc: c["c_sel_minus_unsel"] = c["c_sel"] - c["c_unsel"]; c["c_sel_minus_unsel_se"] = se(g("c_sel") - g("c_unsel"))
            out["cells"][f"k{k}_n{n}"] = c
    return out


def one(args):
    li, name, env, Y = args; rng = np.random.default_rng([640, li]); icc = c6.anova1(Y)["icc"]
    real = run(Y, rng); syn = run(Y, np.random.default_rng([641, li]), synth_icc=icc)
    # equal-cost contrasts need block-level pairs across cells: keep the block means of what they use
    eq = {}
    for label, a, b in EQ:
        e = {}
        for tag, (k, n, m) in (("a", a), ("b", b)):
            for q in (f"q_pool{m}", f"q_fresh{m}", "quality", "rank", f"e_pool{m}"): e[f"{tag}_{q.replace(str(m), '') if q[-1].isdigit() else q}"] = real[(k, n, q)]
        eq[label] = e
    return {"name": name, "env": env, "icc": icc, "real": digest(real), "normal": digest(syn), "eq": eq}


# ------------------------------------------------------------------------------------------------ E helpers
def neff_pr(K):
    L = K.shape[0]; return float(L ** 2 / (K ** 2).sum()), float(L ** 2 / K.sum())


def config_corr():
    """Per algorithm and pair of landscapes: configurations matched on every continuous hyperparameter column (more
    than 16 distinct values) whose values recur in both landscapes; Spearman correlation of the configuration means
    (50 seeds) across the matched configurations. Pairs with fewer than 50 matched configurations (different draws of
    configurations) cannot be measured and are set to zero, as are pairs of different algorithms."""
    from rl2_files import rl2_files
    data = {n: Y for n, e, Y in c6.load("RL-2")}; tabs = {}
    for f in rl2_files():
        n = os.path.basename(f)[:-4]
        if n in data: tabs[n] = pd.read_csv(f, usecols=lambda c: c.startswith("hp_config"))
    fm = lambda x: f"{x:.6g}"; out = {}; blocks = []; order = []
    for alg in ("ppo", "dqn", "sac"):
        names = [n for n in data if n.startswith(alg + "_")]; L = len(names); K = np.eye(L); nm = np.zeros((L, L), int); cols_used = set()
        for a in range(L):
            for b in range(a + 1, L):
                ta, tb = tabs[names[a]], tabs[names[b]]; cols = []
                for col in sorted(set(ta.columns) & set(tb.columns)):
                    if ta[col].dtype != float: continue
                    sa, sb_ = set(map(fm, ta[col])), set(map(fm, tb[col]))
                    if len(sa) > 16 and len(sa & sb_) > 0.5 * min(len(sa), len(sb_)): cols.append(col)
                if not cols: continue
                ka = {tuple(fm(x) for x in row): i for i, row in enumerate(ta[cols].itertuples(index=False))}; kb = {tuple(fm(x) for x in row): i for i, row in enumerate(tb[cols].itertuples(index=False))}
                both = sorted(set(ka) & set(kb)); nm[a, b] = nm[b, a] = len(both)
                if len(both) >= 50 and len(ka) == len(ta) and len(kb) == len(tb):
                    K[a, b] = K[b, a] = stats.spearmanr(data[names[a]].mean(1)[[ka[x] for x in both]], data[names[b]].mean(1)[[kb[x] for x in both]])[0]; cols_used |= set(cols)
        pr, kish = neff_pr(K); iu = np.triu_indices(L, 1); meas = nm[iu] >= 50; off = K[iu]
        out[alg] = {"landscapes": names, "matched_on": sorted(cols_used), "pairs": int(len(off)), "pairs_measured": int(meas.sum()), "n_matched_min_max": [int(nm[iu][meas].min()), int(nm[iu][meas].max())] if meas.any() else [0, 0],
                    "participation_ratio": pr, "kish": kish, "mean_offdiag_measured": float(off[meas].mean()) if meas.any() else float("nan"), "max_offdiag": float(off.max())}
        blocks.append(K); order += names
    L = len(order); K = np.zeros((L, L)); i = 0
    for b in blocks: K[i:i + len(b), i:i + len(b)] = b; i += len(b)
    pr, kish = neff_pr(K); out["overall"] = {"participation_ratio": pr, "kish": kish, "L": L}
    envs = [n.split("_", 1)[1] for n in order]; K1 = K.copy()
    for a in range(L):
        for b in range(L):
            if a != b and envs[a] == envs[b]: K1[a, b] = 1.0
    pr1, kish1 = neff_pr(K1); out["overall_same_env_1"] = {"participation_ratio": pr1, "kish": kish1}
    return out


def env_icc(v, env):
    """One-way random-effects intraclass correlation of a per-landscape statistic within environments (unbalanced),
    and the Kish effective number of landscapes for its mean."""
    v = np.asarray(v, float); env = np.asarray(env); u = sorted(set(env)); ne = np.array([(env == e).sum() for e in u]); N = len(v); a = len(u)
    gm = v.mean(); means = np.array([v[env == e].mean() for e in u]); ssb = (ne * (means - gm) ** 2).sum(); ssw = sum(((v[env == e] - v[env == e].mean()) ** 2).sum() for e in u)
    msb = ssb / (a - 1); msw = ssw / (N - a); n0 = (N - (ne ** 2).sum() / N) / (a - 1); sb = max((msb - msw) / n0, 0.0); rho = sb / (sb + msw) if sb + msw > 0 else 0.0
    return float(rho), float(N ** 2 / (ne * (1 + (ne - 1) * rho)).sum())


def intervals(v, env, stat):
    v = np.asarray(v, float); env = np.asarray(env); dom = np.array([e.split("_")[0] for e in env]); f = np.nanmedian if stat == "median" else np.nanmean
    o = {"point": float(f(v)), "landscapes": c6.cboot(v, np.arange(len(v)), f)[1:], "environments": c6.cboot(v, env, f)[1:], "domains": c6.cboot(v, dom, f)[1:]}
    em = np.array([v[env == e].mean() for e in sorted(set(env))]); h = stats.t.ppf(0.975, len(em) - 1) * em.std(ddof=1) / math.sqrt(len(em))
    o["t_env_means"] = (float(em.mean() - h), float(em.mean() + h)); o["mean_of_env_means"] = float(em.mean()); o["env_negative"] = int((em < 0).sum()); o["env_positive"] = int((em > 0).sum()); o["n_env"] = len(em)
    o["icc_env"], o["neff"] = env_icc(v, env)
    return o


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    log = c6.Log(OUT + ".log"); log(f"rev6_reporting.py  numpy {np.__version__}; RL-2; {N_BLK} x {R_BLK} = {N_BLK * R_BLK} seed permutations per landscape; truth = 30 seeds everywhere; ties uniformly random, seeded; draw of k integrated out")
    data = c6.load("RL-2"); jobs = [(li, name, env, Y) for li, (name, env, Y) in enumerate(data)]
    with Pool(workers) as pool: L = pool.map(one, jobs, chunksize=1)
    log(f"computed at {c6.time.time() - c6.T0:.0f}s"); env = [r["env"] for r in L]; nL = len(L); SUM = {}; E_STATS = []
    G = lambda src, key, a: np.array([r[src]["cells"][key][a] for r in L], float)
    cp = lambda x, n=nL: "%d of %d [%.2f, %.2f]" % ((x, n) + c6.clopper(int(x), n))
    # ------------------------------------------------------------------ D1: bias and error in four units
    unit_names = {"gap": "gaps (per-repetition 95th percentile - median of the truth means; the draft's Table 4 unit)", "pooled": "pooled seed SDs (the draft's Table 3b unit)",
                  "i": "unit (i): the winner's own seed SD on the truth seeds", "ii": "unit (ii): the standard error computed from the winner's n selection seeds"}
    def val(src, key, r, what, unit):
        if unit == "gap": return G(src, key, f"{what}_{r}_gap")
        return G(src, key, f"{what}_{r}_raw") / G(src, key, f"unit_{unit}")
    for src, ttl in (("real", "RL-2"), ("normal", "NORMAL DATA, same code (synthetic landscapes at each landscape's reliability)")):
        for unit in ("gap", "pooled", "i", "ii"):
            log(f"\n## D1. {ttl}: bias of the naive report, and root-mean-square error of the naive, fresh and pooled reports, in {unit_names[unit]}. Median over {nL} landscapes.\n")
            rows = []
            for k in KS:
                for n in MAIN_N:
                    key = f"k{k}_n{n}"; row = [f"best of {k}", n, f"{np.median(val(src, key, 'naive', 'bias', unit)):+.3f}", c6.fq(val(src, key, "naive", "rmse", unit), "%.3f")]
                    for r in [f"fresh{m}" for m in MAIN_M] + [f"pool{m}" for m in MAIN_M]: row.append(f"{np.median(val(src, key, r, 'rmse', unit)):.3f}")
                    tn = G(src, key, "truthnoise_gap") if unit == "gap" else G(src, key, "truthnoise_raw") / G(src, key, f"unit_{unit}"); row.append(f"{np.median(tn):.3f}")
                    row.append(f"{max(abs(np.median(val(src, key, f'fresh{m}', 'bias', unit))) for m in MAIN_M):.3f}"); row.append(" / ".join(f"{np.median(val(src, key, f'pool{m}', 'bias', unit)):+.3f}" for m in (3, 15)))
                    rows.append(row); SUM[f"D1|{src}|{unit}|{key}"] = {r: {"bias_median": float(np.median(val(src, key, r, "bias", unit))), "rmse_median_q": c6.q3(val(src, key, r, "rmse", unit))} for r in ["naive"] + [f"fresh{m}" for m in MAIN_M] + [f"pool{m}" for m in MAIN_M]}
            c6.md(log, ["Search", "Seeds", "naive bias", "naive RMSE (quartiles)"] + [f"fresh m={m}" for m in MAIN_M] + [f"pooled m={m}" for m in MAIN_M] + ["truth noise (RMS)", "largest |median fresh bias|", "pooled bias, m=3 / m=15"], rows)
            if unit == "ii" and src == "real":
                log("\nUnit (ii) is degenerate where the winner's selection seeds are often identical (error bar of zero): landscapes with a zero standard error in more than 5% of searches, per cell: "
                    + "; ".join(f"k={k} n={n}: {(G('real', f'k{k}_n{n}', 'zero_se_share') > 0.05).sum()}" for k in KS for n in MAIN_N) + ". Medians without them:")
                rows = []
                for k in KS:
                    for n in MAIN_N:
                        key = f"k{k}_n{n}"; ok = G("real", key, "zero_se_share") <= 0.05
                        rows.append([f"best of {k}", n, int(ok.sum()), f"{np.median(val(src, key, 'naive', 'bias', unit)[ok]):+.3f}", f"{np.median(val(src, key, 'naive', 'rmse', unit)[ok]):.3f}"] + [f"{np.median(val(src, key, r, 'rmse', unit)[ok]):.3f}" for r in [f"fresh{m}" for m in MAIN_M] + [f"pool{m}" for m in MAIN_M]])
                c6.md(log, ["Search", "Seeds", "landscapes kept", "naive bias", "naive RMSE"] + [f"fresh m={m}" for m in MAIN_M] + [f"pooled m={m}" for m in MAIN_M], rows)
    mcs = [r["real"]["cells"][f"k{k}_n{n}"][f"rmse_{a}_raw_se"] / r["real"]["cells"][f"k{k}_n{n}"]["unit_pooled"] for r in L for k in KS for n in MAIN_N for a in ["naive"] + [f"fresh{m}" for m in MAIN_M] + [f"pool{m}" for m in MAIN_M]]
    log(f"\nMonte Carlo s.e. of one landscape's RMSE, pooled seed SDs: median {np.median(mcs):.4f}, max {np.max(mcs):.4f}; in gaps: median {np.median([r['real']['cells'][f'k{k}_n{n}'][f'rmse_naive_gap_se'] for r in L for k in KS for n in MAIN_N]):.4f}.")
    # ------------------------------------------------------------------ D2: win counts
    for src, ttl in (("real", "RL-2"), ("normal", "NORMAL DATA")):
        log(f"\n## D2. {ttl}: landscapes of {nL} in which the first report has the lower root-mean-square error [exact binomial 95% interval for the proportion]; in round brackets the landscapes whose difference is within 2 Monte Carlo s.e. of zero\n")
        rows = []
        for k in KS:
            for n in MAIN_N:
                key = f"k{k}_n{n}"
                for m in MAIN_M:
                    row = [f"best of {k}", n, m]
                    for a, b, da, db in ((f"fresh{m}", "naive", "naive", f"fresh{m}"), (f"pool{m}", "naive", "naive", f"pool{m}"), (f"pool{m}", f"fresh{m}", f"fresh{m}", f"pool{m}")):
                        d = -G(src, key, f"d_{da}_{db}"); s = G(src, key, f"d_{da}_{db}_se"); w = int((d < 0).sum()); und = int((np.abs(d) < 2 * s).sum())      # d = rmse(a) - rmse(b)
                        SUM[f"D2|{src}|{key}|m{m}|{a}<{b}"] = {"wins": w, "ci": c6.clopper(w, nL), "undecided": und, "median_diff_pooled_sd": float(np.median(d / G(src, key, "unit_pooled")))}
                        row.append(f"{cp(w)} ({und})")
                        if src == "real" and (k, n) in E_CELLS and ((m == n and b == "naive") or (a.startswith("pool") and b.startswith("fresh") and m in (3, 15))): E_STATS.append((f"RMSE {a} - {b}, best of {k} on {n} (pooled seed SDs)", d / G(src, key, "unit_pooled"), "median"))
                    wg = int((G(src, key, f"dg_naive_fresh{m}") > 0).sum()); row.append(wg)
                    rows.append(row)
        c6.md(log, ["Search", "Seeds n", "Fresh m", "fresh beats naive", "pooled beats naive", "pooled beats fresh", "fresh beats naive when errors are divided by each repetition's gap (the draft's count)"], rows)
    # ------------------------------------------------------------------ D3: coverage
    log(f"\n## D3. Coverage of nominal 95% Student-t intervals against the 30-seed truth mean. 'with selection' = the winner's n selection seeds; 'without' = n further seeds of the same winner. Paired per landscape.\n")
    for src, ttl in (("real", "RL-2"), ("normal", "NORMAL DATA")):
        rows = []
        for k in KS:
            for n in MAIN_N:
                key = f"k{k}_n{n}"; cs, cu, d = G(src, key, "c_sel"), G(src, key, "c_unsel"), G(src, key, "c_sel_minus_unsel"); s = G(src, key, "c_sel_minus_unsel_se"); ci = c6.cboot(d, env); lower = int((d < 0).sum())
                SUM[f"D3|{src}|{key}"] = {"with": c6.q3(cs), "without": c6.q3(cu), "paired_diff_median_ci": ci, "lower": lower, "lower_ci": c6.clopper(lower, nL), "sign_p": c6.signtest(lower, int((d != 0).sum())), "min_with": float(cs.min()), "min_without": float(cu.min())}
                if src == "real" and (k, n) in E_CELLS: E_STATS.append((f"coverage with - without selection, best of {k} on {n}", d, "median")); E_STATS.append((f"coverage without selection (n = {n} unused seeds), best of {k}", cu, "median"))
                rows.append([f"best of {k}", n, f"{np.median(cs):.3f} ({cs.min():.2f} to {cs.max():.2f})", f"{np.median(cu):.3f} ({cu.min():.2f} to {cu.max():.2f})", f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]", f"{cp(lower)}; p = {c6.signtest(lower, int((d != 0).sum())):.3f}",
                             int((np.abs(d) < 2 * s).sum()), f"{np.median(G(src, key, 'z_sel')):.3f} / {np.median(G(src, key, 'z_unsel')):.3f}"] + [f"{np.median(G(src, key, f'c_fresh{m}')):.3f}" for m in MAIN_M] + [f"{np.median(G(src, key, f'c_pool{m}')):.3f}" for m in MAIN_M])
        log(f"\n{ttl}\n")
        c6.md(log, ["Search", "Seeds", "with selection: median (min to max)", "without selection: median (min to max)", "paired difference, median [environments resampled]", "landscapes lower with selection [binomial]; sign test", "within 2 MC s.e. of zero", "zero-width share with / without (medians)"]
              + [f"fresh m={m}" for m in MAIN_M] + [f"pooled m={m}" for m in MAIN_M], rows)
    log(f"\nMonte Carlo s.e. of one landscape's coverage: median {np.median([r['real']['cells'][f'k{k}_n{n}']['c_sel_se'] for r in L for k in KS for n in MAIN_N]):.4f}; of a paired difference: {np.median([r['real']['cells'][f'k{k}_n{n}']['c_sel_minus_unsel_se'] for r in L for k in KS for n in MAIN_N]):.4f}.")
    log("An exact 95% interval on N normal seeds covers the MEAN OF 30 further seeds (not the true mean) with probability: " + ", ".join(f"N={N}: {2 * stats.t.cdf(stats.t.ppf(0.975, N - 1) / math.sqrt(1 + N / 30), N - 1) - 1:.3f}" for N in (3, 5, 8, 10, 13, 15, 18, 20)) + " (the benchmark for the NORMAL DATA rows without selection).")
    log("\nPer landscape, best of 8 on 5 seeds: coverage with selection / without / fresh m = 15; reliability; (RL-2 against its normal twin)")
    for r in sorted(L, key=lambda r: r["real"]["cells"]["k8_n5"]["c_unsel"]):
        a, b = r["real"]["cells"]["k8_n5"], r["normal"]["cells"]["k8_n5"]; log(f"   {r['name']:34s} {a['c_sel']:.3f} / {a['c_unsel']:.3f} / {a['c_fresh15']:.3f}   reliability {r['icc']:.2f}   normal twin {b['c_sel']:.3f} / {b['c_unsel']:.3f} / {b['c_fresh15']:.3f}")
    # ------------------------------------------------------------------ D5: equal cost
    log(f"\n## D5. Equal total runs: allocation A minus allocation B, per landscape (pooled report error in pooled seed SDs; quality = (winner's truth - median configuration) / gap; rank = percentile rank of the winner's truth)\n")
    rows = []
    for label, a, b in EQ:
        row = [label]
        for q, kind in (("q_pool", "rmse"), ("q_fresh", "rmse"), ("quality", "mean"), ("rank", "mean")):
            if kind == "rmse":
                d = np.array([(math.sqrt(r["eq"][label]["a_" + q].mean()) - math.sqrt(r["eq"][label]["b_" + q].mean())) / r["real"]["pooled_sd"] for r in L])
                s = np.array([np.std(np.sqrt(r["eq"][label]["a_" + q]) - np.sqrt(r["eq"][label]["b_" + q]), ddof=1) / math.sqrt(N_BLK) / r["real"]["pooled_sd"] for r in L])
            else:
                d = np.array([r["eq"][label]["a_" + q].mean() - r["eq"][label]["b_" + q].mean() for r in L]); s = np.array([np.std(r["eq"][label]["a_" + q] - r["eq"][label]["b_" + q], ddof=1) / math.sqrt(N_BLK) for r in L])
            ci = c6.cboot(d, env); better = int((d < 0).sum()) if kind == "rmse" else int((d > 0).sum()); mci = c6.cboot(d, env, np.nanmean)
            SUM[f"D5|{label}|{q}"] = {"median_ci": ci, "mean_ci": mci, "A_better": better, "ci": c6.clopper(better, nL), "undecided": int((np.abs(d) < 2 * s).sum()), "per_landscape": d.tolist()}
            E_STATS.append((f"equal cost, {label}: {q}", d, "median"))
            row.append(f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]; mean {mci[0]:+.3f} [{mci[1]:+.3f}, {mci[2]:+.3f}]; A better in {cp(better)} ({int((np.abs(d) < 2 * s).sum())})")
        rows.append(row)
    c6.md(log, ["Contrast (A vs B)", "pooled report error: median [env. interval]; mean; landscapes", "fresh-only error", "quality of the selected configuration", "rank of the selected configuration"], rows)
    log("In round brackets: landscapes whose difference is within 2 Monte Carlo s.e. of zero. Errors include the noise of the 30-seed truth.")
    for label, a, b in EQ:
        log(f"   {label}: bias of the pooled report, A / B, median over landscapes in pooled seed SDs: {np.median([r['eq'][label]['a_e_pool'].mean() / r['real']['pooled_sd'] for r in L]):+.3f} / {np.median([r['eq'][label]['b_e_pool'].mean() / r['real']['pooled_sd'] for r in L]):+.3f}")
    # ------------------------------------------------------------------ E
    log(f"\n## E1. Intervals for D summaries under four resampling schemes (percentile bootstrap, 4,000 resamples): landscapes (19 units), environments (10 clusters; the draft's), domains (3 clusters: brax, cc, xland); and a Student-t interval over the 10 environment means (for the mean)\n")
    for k, n in E_CELLS:
        key = f"k{k}_n{n}"; E_STATS.append((f"naive bias, best of {k} on {n} (unit (ii), own SE)", G("real", key, "bias_naive_raw") / G("real", key, "unit_ii"), "median")); E_STATS.append((f"naive bias, best of {k} on {n} (pooled seed SDs)", G("real", key, "bias_naive_raw") / G("real", key, "unit_pooled"), "median"))
        E_STATS.append((f"coverage, fresh m = 15, best of {k} on {n}", G("real", key, "c_fresh15"), "median"))
    rows = []; ES = {}
    for label, v, stat in E_STATS:
        o = intervals(v, env, stat); ES[label] = o; w = lambda t: t[1] - t[0]
        rows.append([label, f"{o['point']:+.3f}", "[%+.3f, %+.3f]" % o["landscapes"], "[%+.3f, %+.3f]" % o["environments"], "[%+.3f, %+.3f]" % o["domains"], f"{w(o['environments']) / w(o['landscapes']):.2f} / {w(o['domains']) / w(o['landscapes']):.2f}",
                     f"{o['mean_of_env_means']:+.3f} [%+.3f, %+.3f]" % o["t_env_means"], f"{o['env_negative']} / {o['env_positive']} of {o['n_env']}", f"{o['icc_env']:.2f}", f"{o['neff']:.1f}"])
    c6.md(log, ["Quantity (median over landscapes)", "point", "landscapes resampled", "environments resampled", "domains resampled", "width relative to landscape resampling: environments / domains", "mean of environment means [t interval, 9 d.f.]",
                "environments with a negative / positive mean", "intraclass correlation within environments", "effective number of landscapes for a mean (Kish)"], rows)
    changed = [l for l, o in ES.items() if (o["landscapes"][0] > 0 or o["landscapes"][1] < 0) != (o["environments"][0] > 0 or o["environments"][1] < 0)]
    changed_t = [l for l, o in ES.items() if (o["environments"][0] > 0 or o["environments"][1] < 0) != (o["t_env_means"][0] > 0 or o["t_env_means"][1] < 0)]
    log(f"\nQuantities whose interval excludes zero under one of landscape / environment resampling and not the other: {len(changed)}" + ("".join("\n   " + x for x in changed)))
    log(f"Quantities whose environment-bootstrap interval (of the median) and t interval over environment means (of the mean) disagree about zero: {len(changed_t)}" + ("".join("\n   " + x for x in changed_t)))
    ne = pd.Series(env).value_counts(); cc = config_corr(); rho = np.array([o["icc_env"] for o in ES.values()]); nf = np.array([o["neff"] for o in ES.values()])
    log(f"\n## E2. Effective number of independent landscapes, RL-2\n")
    log(f"(1) Design: 19 landscapes in 10 environments (sizes {', '.join(f'{k} {v}' for k, v in ne.items())}) and 3 domains. If landscapes of one environment were perfectly dependent the effective number for a mean would be 19^2 / sum(n_e^2) = {19 ** 2 / (ne ** 2).sum():.1f}; the number of clusters is 10.")
    log(f"(2) From the D statistics themselves ({len(ES)} quantities above): intraclass correlation within environments, median {np.median(rho):.2f}, quartiles {np.percentile(rho, 25):.2f} to {np.percentile(rho, 75):.2f}, range {rho.min():.2f} to {rho.max():.2f}; "
        f"Kish effective number of landscapes for a mean: median {np.median(nf):.1f}, quartiles {np.percentile(nf, 25):.1f} to {np.percentile(nf, 75):.1f}, range {nf.min():.1f} to {nf.max():.1f}. Each correlation is estimated from 19 values in 10 groups and is very imprecise.")
    for alg in ("ppo", "dqn", "sac"):
        o = cc[alg]; log(f"(3) {alg}: {len(o['landscapes'])} landscapes; {o['pairs_measured']} of {o['pairs']} pairs share configurations ({o['n_matched_min_max'][0]} to {o['n_matched_min_max'][1]} matched on {', '.join(c.replace('hp_config.', '') for c in o['matched_on'])}); "
                             f"mean Spearman correlation of configuration means over those pairs {o['mean_offdiag_measured']:+.2f} (max {o['max_offdiag']:+.2f}); participation ratio {o['participation_ratio']:.1f} of {len(o['landscapes'])}, Kish {o['kish']:.1f}")
    log(f"(3) all 19, correlation between algorithms set to zero (an upper bound): participation ratio {cc['overall']['participation_ratio']:.1f} (rev5_dependence.py: 12.1), Kish {cc['overall']['kish']:.1f} (rev5: 13.3); with landscapes of the same environment under different algorithms set to perfectly dependent: {cc['overall_same_env_1']['participation_ratio']:.1f} and {cc['overall_same_env_1']['kish']:.1f} (rev5: 7.6 and 8.0).")
    json.dump(c6.jsonable({"settings": {"N_BLK": N_BLK, "R_BLK": R_BLK, "KS": KS, "NS": NS, "MS": MS, "truth_seeds": 30, "tie_rel": c6.TIE_REL},
                           "per_landscape": [{"name": r["name"], "env": r["env"], "icc": r["icc"], "real": r["real"], "normal": r["normal"]} for r in L], "summary": SUM, "E_intervals": ES, "E_config_corr": cc}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
