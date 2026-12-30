"""A hierarchical (environment-level) model for the RL-2 intervals of Sections 4 and 5, and an
adjustment for the number of comparisons.

Run:  python -I -B pilots/rev7_hier.py
Reads pilots/out/rev6_reporting.json (per-landscape values of the main run); writes pilots/out/rev7_hier.log and
pilots/out/rev7_hier.json. One process.

Data: the 19 RL-2 landscapes lie in 10 environments (1 or 2 landscapes each) and 3 algorithms (DQN 5, PPO 10, SAC 4).
Per landscape l and each of the six cells (best of 4, 8, 16 on 3 and 5 seeds), five quantities (the family of 30):
  Q1  RMSE of the fresh-seed mean at m = n minus RMSE of the naive score      (pooled seed SDs)
  Q2  RMSE of the pooled mean at m = n minus RMSE of the naive score
  Q3  RMSE of the pooled mean at m = n minus RMSE of the fresh-seed mean
  Q4  coverage of the t-interval on n unused seeds minus 0.95
  Q5  coverage with selection minus coverage without selection
Models, fitted by restricted maximum likelihood (own code: profile likelihood over the variance ratios):
  M1  y_l = mu + u_env(l) + e_l                       environment random
  M2  y_l = mu + a_alg(l) + u_env(l) + e_l            environment random, algorithm FIXED with sum-to-zero coding, so mu
                                                      is the mean of the three algorithm means (PRIMARY)
  M3  y_l = mu + v_alg(l) + u_env(l) + e_l            environment and algorithm both random (crossed)
Intervals for mu:
  Wald-t    mu_hat +- t(0.975, df) se, df = 9 (environments - 1) for M1 and M2. For M3 the same df is printed for
            reference only: with three algorithm levels a random algorithm effect leaves about 2 degrees of freedom.
  boot-t    parametric bootstrap of the studentised pivot: B data sets simulated from the fitted model, refitted, and
            the 2.5th and 97.5th percentiles of (mu* - mu_hat) / se* used in place of the t quantiles. It carries the
            uncertainty of the variance components, including the algorithm variance of M3.
Multiplicity over the 30 quantities (M2, Wald-t p-values): Holm-adjusted p-values and Bonferroni simultaneous 95%
intervals (t quantile at 1 - 0.025 / 30).
Not modelled: the Monte Carlo error of a landscape's value (its median is printed; it is small against the spread
between landscapes) and the error from the finite number of seeds per configuration.
Fixed before any result of this script was seen: the 30 quantities, M2 as the primary model, df = 9, B.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, math, sys
import numpy as np
from scipy import optimize, stats
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev7_hier"; SRC = "pilots/out/rev6_reporting.json"; CELLS = [(k, n) for k in (4, 8, 16) for n in (3, 5)]; B = 500; DF = 9


def reml(y, X, Zs):
    """REML for y = X beta + sum_j Z_j u_j + e. Returns beta, cov(beta), sigma2, lambdas (variance ratios), -2 restricted log-likelihood."""
    n, p = X.shape; G = [Z @ Z.T for Z in Zs]

    def parts(lam):
        H = np.eye(n) + sum(l * g for l, g in zip(lam, G)); Hi = np.linalg.inv(H); A = X.T @ Hi @ X; Ai = np.linalg.inv(A); beta = Ai @ X.T @ Hi @ y; r = y - X @ beta
        s2 = float(r @ Hi @ r) / (n - p); return beta, Ai, s2, np.linalg.slogdet(H)[1], np.linalg.slogdet(A)[1]

    def nll(t):
        beta, Ai, s2, ldH, ldA = parts(np.exp(t)); return (n - p) * math.log(max(s2, 1e-300)) + ldH + ldA
    best = None
    for start in ([-1.0] * len(Zs), [1.0] * len(Zs), [-6.0] * len(Zs)):
        o = optimize.minimize(nll, start, method="L-BFGS-B", bounds=[(-12, 8)] * len(Zs))
        if best is None or o.fun < best.fun: best = o
    lam = np.exp(best.x); lam = np.where(lam < 1e-5, 0.0, lam); beta, Ai, s2, _, _ = parts(lam)
    return beta, s2 * Ai, s2, lam, float(best.fun)


def fit_mu(y, X, Zs):
    beta, cov, s2, lam, _ = reml(y, X, Zs); return float(beta[0]), float(math.sqrt(cov[0, 0])), s2, lam, beta


def boot_t(y, X, Zs, rng, B):
    mu, se, s2, lam, beta = fit_mu(y, X, Zs); piv = []
    for _ in range(B):
        ys = X @ beta + sum(math.sqrt(s2 * l) * (Z @ rng.standard_normal(Z.shape[1])) for l, Z in zip(lam, Zs)) + math.sqrt(s2) * rng.standard_normal(len(y))
        m_, s_, _, _, _ = fit_mu(ys, X, Zs)
        if s_ > 0: piv.append((m_ - mu) / s_)
    lo, hi = np.percentile(piv, [2.5, 97.5]); return mu - hi * se, mu - lo * se


def main():
    log = c6.Log(OUT + ".log"); J = json.load(open(SRC)); L = J["per_landscape"]; rng = np.random.default_rng(750)
    names = [r["name"] for r in L]; env = [r["env"] for r in L]; alg = [nm.split("_")[0] for nm in names]; n = len(L)
    ue = sorted(set(env)); ua = sorted(set(alg)); Ze = np.array([[e == u for u in ue] for e in env], float); Za = np.array([[a == u for u in ua] for a in alg], float)
    code = {ua[0]: (1, 0), ua[1]: (0, 1), ua[2]: (-1, -1)}; X1 = np.ones((n, 1)); X2 = np.column_stack([np.ones(n), [code[a][0] for a in alg], [code[a][1] for a in alg]])
    log(f"rev7_hier.py: {n} landscapes, environments {len(ue)} (sizes {[int(Ze[:, i].sum()) for i in range(len(ue))]}), algorithms {dict((u, int(Za[:, i].sum())) for i, u in enumerate(ua))}; B = {B}; Wald df = {DF}")
    Q = {}
    for k, nn in CELLS:
        key = f"k{k}_n{nn}"; g = lambda a: np.array([r["real"]["cells"][key][a] / (r["real"]["pooled_sd"] if a.startswith("d_") else 1.0) for r in L]); gs = lambda a: np.array([r["real"]["cells"][key][a] / (r["real"]["pooled_sd"] if a.startswith("d_") else 1.0) for r in L])
        Q[f"Q1 RMSE fresh{nn} - naive, best of {k} on {nn}"] = (-g(f"d_naive_fresh{nn}"), gs(f"d_naive_fresh{nn}_se"))
        Q[f"Q2 RMSE pooled{nn} - naive, best of {k} on {nn}"] = (-g(f"d_naive_pool{nn}"), gs(f"d_naive_pool{nn}_se"))
        Q[f"Q3 RMSE pooled{nn} - fresh{nn}, best of {k} on {nn}"] = (-g(f"d_fresh{nn}_pool{nn}"), gs(f"d_fresh{nn}_pool{nn}_se"))
        Q[f"Q4 coverage without selection - 0.95, best of {k} on {nn}"] = (g("c_unsel") - 0.95, gs("c_unsel_se"))
        Q[f"Q5 coverage with - without selection, best of {k} on {nn}"] = (g("c_sel_minus_unsel"), gs("c_sel_minus_unsel_se"))
    # check against the main run's own summary (E_intervals: median over landscapes)
    chk = []
    for nm, (y, _) in Q.items():
        for ek, ev in J["E_intervals"].items():
            a = nm.split(" ", 1)[1].replace("pooled", "pool")
            if ek.startswith(a.replace(" - 0.95", "")) and "Q4" not in nm: chk.append(abs(np.median(y) - ev["point"]))
    log(f"check: the medians of {len(chk)} quantities rebuilt here against rev6_reporting.json's E_intervals 'point': largest absolute difference {max(chk):.2e}")
    res = {}; rows = []; tq = stats.t.ppf(0.975, DF); tb = stats.t.ppf(1 - 0.025 / len(Q), DF)
    for nm, (y, mc) in Q.items():
        med = c6.cboot(y, env); mean = c6.cboot(y, env, stat=np.nanmean); r = {"median_envboot": med, "mean_envboot": mean, "mcse_landscape_median": float(np.median(mc)), "sd_between_landscapes": float(y.std(ddof=1))}
        em = np.array([y[np.array(env) == u].mean() for u in ue]); tm = em.mean(); ts = em.std(ddof=1) / math.sqrt(len(ue)); r["t_env_means"] = [float(tm), float(tm - tq * ts), float(tm + tq * ts)]
        for tag, X, Zs in (("M1", X1, [Ze]), ("M2", X2, [Ze]), ("M3", X1, [Ze, Za])):
            mu, se, s2, lam, beta = fit_mu(y, X, Zs); lo, hi = boot_t(y, X, Zs, rng, B)
            r[tag] = {"mu": mu, "se": se, "wald": [mu - tq * se, mu + tq * se], "boot_t": [float(lo), float(hi)], "sigma2": s2, "var_ratio": lam.tolist(), "icc_env": float(lam[0] / (1 + lam.sum())),
                      "p_wald": float(2 * stats.t.sf(abs(mu / se), DF)) if se > 0 else float("nan")}
            if tag == "M2": r[tag]["alg_effects"] = {ua[0]: float(beta[1]), ua[1]: float(beta[2]), ua[2]: float(-beta[1] - beta[2])}; r[tag]["bonferroni"] = [mu - tb * se, mu + tb * se]
            if tag == "M3": r[tag]["icc_alg"] = float(lam[1] / (1 + lam.sum()))
        res[nm] = r
    # Holm over the family (M2 Wald p-values)
    nmz = list(res); p = np.array([res[a]["M2"]["p_wald"] for a in nmz]); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); adj[j] = run
    for a, v in zip(nmz, adj): res[a]["M2"]["p_holm"] = float(v)
    f = lambda t, fmt="%+.3f": (fmt + " [" + fmt + ", " + fmt + "]") % tuple(t)
    for a in nmz:
        r = res[a]; M2 = r["M2"]; M3 = r["M3"]
        rows.append([a, f(r["median_envboot"]), f(r["t_env_means"]), f([M2["mu"]] + M2["wald"]), "[%+.3f, %+.3f]" % tuple(M2["boot_t"]), f([M3["mu"]] + M3["boot_t"]), f"{M2['icc_env']:.2f} / {M3['icc_alg']:.2f}", f"{M2['p_wald']:.4f} / {M2['p_holm']:.3f}", "[%+.3f, %+.3f]" % tuple(M2["bonferroni"]), f"{r['mcse_landscape_median']:.4f}"])
    log("\n## H1. RL-2, 30 quantities. Existing intervals: median over landscapes [environments resampled], mean of environment means [Student-t, 9 d.f.]. Model M2 (primary): mu [Wald-t, 9 d.f.] and its parametric bootstrap-t interval; M3 (crossed random effects): mu [bootstrap-t]; share of variance between environments (M2) / between algorithms (M3); p (M2, Wald) / Holm-adjusted over the 30; Bonferroni simultaneous 95% interval (M2); median Monte Carlo s.e. of a landscape's value.\n")
    c6.md(log, ["Quantity", "median [env bootstrap]", "mean of env means [t]", "M2 mu [Wald-t]", "M2 bootstrap-t", "M3 mu [bootstrap-t]", "variance share env / alg", "p / Holm p", "Bonferroni interval", "MC s.e."], rows)
    # agreement about zero
    sign = lambda lo, hi: -1 if hi < 0 else (1 if lo > 0 else 0)
    def count(fn): return sum(1 for a in nmz if fn(res[a]))
    log("\n## H2. Do the intervals agree about zero? (30 quantities)")
    for q in ("Q1", "Q2", "Q3", "Q4", "Q5"):
        sub = [a for a in nmz if a.startswith(q)]
        log(f"   {q}: excludes zero in x of {len(sub)} cells: env-bootstrap of the median {sum(sign(*res[a]['median_envboot'][1:]) != 0 for a in sub)}; t over env means {sum(sign(*res[a]['t_env_means'][1:]) != 0 for a in sub)}; "
            f"M1 Wald {sum(sign(*res[a]['M1']['wald']) != 0 for a in sub)}; M2 Wald {sum(sign(*res[a]['M2']['wald']) != 0 for a in sub)}; M2 bootstrap-t {sum(sign(*res[a]['M2']['boot_t']) != 0 for a in sub)}; M3 bootstrap-t {sum(sign(*res[a]['M3']['boot_t']) != 0 for a in sub)}; "
            f"M2 after Holm (p < 0.05) {sum(res[a]['M2']['p_holm'] < 0.05 for a in sub)}; M2 Bonferroni interval {sum(sign(*res[a]['M2']['bonferroni']) != 0 for a in sub)}")
    w = lambda a, m, key: res[a][m][key][1] - res[a][m][key][0]
    log(f"\nInterval width relative to the environment-resampled interval of the median (median over the 30 quantities): t over env means {np.median([(res[a]['t_env_means'][2] - res[a]['t_env_means'][1]) / (res[a]['median_envboot'][2] - res[a]['median_envboot'][1]) for a in nmz]):.2f}; "
        f"M2 Wald {np.median([w(a, 'M2', 'wald') / (res[a]['median_envboot'][2] - res[a]['median_envboot'][1]) for a in nmz]):.2f}; M2 bootstrap-t {np.median([w(a, 'M2', 'boot_t') / (res[a]['median_envboot'][2] - res[a]['median_envboot'][1]) for a in nmz]):.2f}; "
        f"M3 bootstrap-t {np.median([w(a, 'M3', 'boot_t') / (res[a]['median_envboot'][2] - res[a]['median_envboot'][1]) for a in nmz]):.2f}; M2 Bonferroni {np.median([w(a, 'M2', 'bonferroni') / (res[a]['median_envboot'][2] - res[a]['median_envboot'][1]) for a in nmz]):.2f}")
    log(f"Share of variance between environments (M2), median over quantities {np.median([res[a]['M2']['icc_env'] for a in nmz]):.2f} (range {min(res[a]['M2']['icc_env'] for a in nmz):.2f} to {max(res[a]['M2']['icc_env'] for a in nmz):.2f}); between algorithms (M3), median {np.median([res[a]['M3']['icc_alg'] for a in nmz]):.2f} (range {min(res[a]['M3']['icc_alg'] for a in nmz):.2f} to {max(res[a]['M3']['icc_alg'] for a in nmz):.2f}); quantities with a zero algorithm variance {sum(res[a]['M3']['icc_alg'] == 0 for a in nmz)} of {len(nmz)}")
    json.dump(c6.jsonable({"settings": {"B": B, "DF": DF, "cells": CELLS, "algorithms": ua, "environments": ue}, "quantities": res, "per_landscape": {a: {"y": Q[a][0], "mcse": Q[a][1], "names": names, "env": env} for a in nmz}}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
