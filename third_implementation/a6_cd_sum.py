"""Separate check (c), (d): environment-level intervals for its own per-landscape values (a6_cd_s*.json) and for the main ones
(rev7_hier.json per_landscape), own REML fit of M2, Holm with different families."""
import json, math, sys
import numpy as np
from scipy import optimize, stats
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_core as co
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
here = json.load(open(f"{ROOT}/third_implementation/a6_cd_s1.json")); H = json.load(open(f"{ROOT}/pilots/out/rev7_hier.json"))
names = [r["name"] for r in here]; env = np.array([r["env"] for r in here]); alg = np.array([r["algo"] for r in here]); ue = sorted(set(env)); ua = sorted(set(alg)); n = len(names)
CELLS = [(k, s) for k in (4, 8, 16) for s in (3, 5)]


def their(q, k, s):
    key = [x for x in H["per_landscape"] if x.startswith(q) and x.endswith(f"best of {k} on {s}")][0]; pl = H["per_landscape"][key]
    assert pl["names"] == names, "landscape order differs"; return np.array(pl["y"], float), H["quantities"][key]


def reml_m2(y, df=9, fixed_alg=True):
    """y = X b + Z u + e, u_env ~ N(0, lam s2). Profile restricted likelihood in log(lam), bounded scalar search plus the lam = 0 boundary."""
    code = {ua[0]: (1, 0), ua[1]: (0, 1), ua[2]: (-1, -1)}
    X = np.column_stack([np.ones(n)] + ([[code[a][0] for a in alg], [code[a][1] for a in alg]] if fixed_alg else [])); Z = (env[:, None] == np.array(ue)[None, :]).astype(float); p = X.shape[1]

    def parts(lam):
        V = np.eye(n) + lam * Z @ Z.T; Vi = np.linalg.inv(V); A = X.T @ Vi @ X; Ai = np.linalg.inv(A); b = Ai @ X.T @ Vi @ y; r = y - X @ b; s2 = float(r @ Vi @ r) / (n - p)
        return b, Ai, s2, (n - p) * math.log(s2) + np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1]
    o = optimize.minimize_scalar(lambda t: parts(math.exp(t))[3], bounds=(-14, 10), method="bounded"); lam = math.exp(o.x)
    if parts(0.0)[3] <= o.fun: lam = 0.0
    b, Ai, s2, _ = parts(lam); se = math.sqrt(s2 * Ai[0, 0]); tq = stats.t.ppf(0.975, df)
    return {"mu": float(b[0]), "se": se, "lo": b[0] - tq * se, "hi": b[0] + tq * se, "p": float(2 * stats.t.sf(abs(b[0] / se), df)), "lam": lam, "s2": s2}


def env_stats(y):
    em = np.array([y[env == u].mean() for u in ue]); m = em.mean(); s = em.std(ddof=1) / math.sqrt(len(ue)); tq = stats.t.ppf(0.975, len(ue) - 1)
    bm = co.cluster_boot(y, env, stat=np.mean, B=10000); bmed = co.cluster_boot(y, env, stat=np.median, B=10000)
    # bootstrap-t over environment means (studentised), and the algorithm-balanced mean with environments resampled
    rng = np.random.default_rng(77); piv = []
    for _ in range(10000):
        e = em[rng.integers(0, len(ue), len(ue))]; sd = e.std(ddof=1)
        if sd > 0: piv.append((e.mean() - m) / (sd / math.sqrt(len(ue))))
    lo, hi = np.percentile(piv, [2.5, 97.5])
    def balanced(ix):
        ix = ix.astype(int); return np.mean([y[ix][alg[ix] == a].mean() for a in ua if (alg[ix] == a).any()])
    bb = co.cluster_boot(np.arange(n), env, stat=balanced, B=10000)
    neg_l = int((y < 0).sum()); neg_e = int((em < 0).sum())
    return {"t_env": (m, m - tq * s, m + tq * s), "p_t_env": float(2 * stats.t.sf(abs(m / s), len(ue) - 1)), "boot_mean": bm, "boot_median": bmed, "boott_env": (m, m - hi * s, m - lo * s), "boot_balanced": bb, "neg_l": neg_l, "neg_e": neg_e,
            "sign_p_env": float(stats.binomtest(neg_e, len(ue), 0.5).pvalue), "wilcoxon_env_p": float(stats.wilcoxon(em).pvalue)}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); adj[j] = run
    return adj


f3 = lambda t: "%+.3f [%+.3f, %+.3f]" % tuple(t)
print("landscapes", n, "environments", len(ue), {u: int((env == u).sum()) for u in ue}, "algorithms", {a: int((alg == a).sum()) for a in ua})
ALL = {}
for q in ("Q1", "Q2", "Q3", "Q4", "Q5"):
    for k, s in CELLS:
        ym = np.array([r["cells"][f"{k}|{s}"][q] for r in here]); sem = np.array([r["cells"][f"{k}|{s}"][q + "_se"] for r in here]); yt, qt = their(q, k, s)
        ALL[(q, k, s)] = {"here": ym, "main": yt, "m2_mine": reml_m2(ym), "m2_theirs": reml_m2(yt), "m2_theirs_reported": qt["M2"], "se": sem}
for q in ("Q5", "Q1"):
    print(f"\n===== {q}: {'coverage with minus without selection' if q == 'Q5' else 'RMSE fresh (m = n) minus RMSE naive, pooled seed SDs'}")
    for k, s in CELLS:
        A = ALL[(q, k, s)]; ym, yt = A["here"], A["main"]; es = env_stats(ym); m2 = A["m2_mine"]; r = A["m2_theirs_reported"]; m2t = A["m2_theirs"]
        z = (ym - yt) / np.maximum(A["se"], 1e-12)
        print(f"\nbest of {k} on {s}: per-landscape here vs main: max |diff| {np.abs(ym - yt).max():.4f}, median |diff| {np.median(np.abs(ym - yt)):.4f}; median MC s.e. (here) {np.median(A['se']):.4f}, max {A['se'].max():.4f}")
        print(f"   main M2 as reported      {r['mu']:+.3f} [{r['wald'][0]:+.3f}, {r['wald'][1]:+.3f}] p {r['p_wald']:.4f} Holm {r['p_holm']:.3f}")
        print(f"   own REML on main values   {f3((m2t['mu'], m2t['lo'], m2t['hi']))} p {m2t['p']:.4f} lam {m2t['lam']:.3f}")
        print(f"   own REML on own values      {f3((m2['mu'], m2['lo'], m2['hi']))} p {m2['p']:.4f} lam {m2['lam']:.3f}   (df 7: p {2 * stats.t.sf(abs(m2['mu'] / m2['se']), 7):.4f})")
        print(f"   here: mean of env means, t(9) {f3(es['t_env'])} p {es['p_t_env']:.4f}; env bootstrap of mean {f3(es['boot_mean'])}; bootstrap-t over env means {f3(es['boott_env'])}; algorithm-balanced mean, env bootstrap {f3(es['boot_balanced'])}")
        print(f"   here: median, env bootstrap {f3(es['boot_median'])}; negative in {es['neg_l']} of {n} landscapes, {es['neg_e']} of {len(ue)} environment means (sign test p {es['sign_p_env']:.3f}; Wilcoxon over env means p {es['wilcoxon_env_p']:.3f})")
# Holm with different families, on own values and the main ones
for src in ("m2_mine", "m2_theirs"):
    keys = list(ALL); p = np.array([ALL[kk][src]["p"] for kk in keys]); a30 = holm(p)
    q1 = [i for i, kk in enumerate(keys) if kk[0] == "Q1"]; q15 = [i for i, kk in enumerate(keys) if kk[0] in ("Q1", "Q5")]
    a6 = holm(p[q1]); a12 = holm(p[q15]); se_ = np.array([ALL[kk][src]["se"] for kk in keys]); mu_ = np.array([ALL[kk][src]["mu"] for kk in keys]); p7 = 2 * stats.t.sf(np.abs(mu_ / se_), 7); a30_7 = holm(p7)
    bh = np.empty(len(p)); o = np.argsort(p); m = len(p); run = 1.0
    for rank, j in list(enumerate(o))[::-1]: run = min(run, p[j] * m / (rank + 1)); bh[j] = run
    print(f"\n== Holm, source {src}: Q1 cells (k, n): raw p / Holm over 30 / Holm over the 12 (Q1, Q5) / Holm over the 6 Q1 / Holm over 30 with df 7 / BH over 30")
    for jj, i in enumerate(q1): print(f"   {keys[i][1:]}: {p[i]:.4f} / {a30[i]:.3f} / {a12[q15.index(i)]:.3f} / {a6[jj]:.3f} / {a30_7[i]:.3f} / {bh[i]:.3f}")
    print(f"   counts < 0.05: raw {int((p[q1] < 0.05).sum())}; Holm 30: {int((a30[q1] < 0.05).sum())}; Holm 12: {int((a12[[q15.index(i) for i in q1]] < 0.05).sum())}; Holm 6: {int((a6 < 0.05).sum())}; Holm 30, df 7: {int((a30_7[q1] < 0.05).sum())}; BH 30: {int((bh[q1] < 0.05).sum())}")
    q5 = [i for i, kk in enumerate(keys) if kk[0] == "Q5"]; print(f"   Q5 raw p: {np.round(p[q5], 3).tolist()}; others (Q2, Q3, Q4) max raw p {max(p[i] for i, kk in enumerate(keys) if kk[0] in ('Q2', 'Q3', 'Q4')):.2e}")
# size of the M2 Wald-t(9) test under its own fitted model (null mu = 0), Q1 at (16, 3) and Q5 at (16, 3)
rng = np.random.default_rng(5); Z = (env[:, None] == np.array(ue)[None, :]).astype(float)
for q in ("Q1", "Q5"):
    m2 = ALL[(q, 16, 3)]["m2_mine"]; rej = 0; N = 2000
    for _ in range(N):
        ys = math.sqrt(m2["s2"] * m2["lam"]) * (Z @ rng.standard_normal(len(ue))) + math.sqrt(m2["s2"]) * rng.standard_normal(n); rej += reml_m2(ys)["p"] < 0.05
    print(f"\nsize of the M2 Wald-t(9) test at nominal 0.05 under the fitted normal model, {q} (16, 3): {rej / N:.3f} (s.e. {math.sqrt(rej / N * (1 - rej / N) / N):.3f})")
