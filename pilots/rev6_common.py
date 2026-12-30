"""Shared helpers for the rev6_*.py analyses.

Imports the loaders of the two main collections from rev5_reliability.py (which has a __main__ guard and takes
them from arl_v2.py / arl_rep50.py); every statistic below is written here from scratch.

Conventions used by every rev6 script
  landscape   C x S array of final returns (configurations x seeds) after the original floor rule (missing or
              non-finite values, and values below Q1 - 3 IQR, are set to Q1 - 3 IQR).
  search      best of k configurations by the mean of n selection seeds.
  TIES        broken uniformly at random with a seeded generator: scores are first rounded to 1e-9 of the landscape's
              range (so that two means of the same values summed in a different order are a tie), then ordered by
              (score, an independent uniform random key).  One rule, everywhere in rev6.
  draw of k   integrated out: after the tie-broken ordering, the configuration at descending rank j (0-based) of the
              C candidates is the best of a uniformly random k-subset with probability C(C-1-j, k-1) / C(C, k).
              `winner_expect` returns, per repetition, the expectation over the k-subset of any quantity that
              depends on the winner only.  The Monte Carlo error left is that of the seed draws (and of the tie keys).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import math, sys, time
import numpy as np
from scipy import stats
from scipy.integrate import quad

sys.dont_write_bytecode = True
if "pilots" not in sys.path: sys.path.insert(0, "pilots")

T0 = time.time()
TIE_REL = 1e-9


class Log:
    def __init__(self, path): self.f = open(path, "w")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


def load(coll):
    """[(name, environment, C x S array)] for 'RL-1' (42 landscapes) or 'RL-2' (19)."""
    import rev5_reliability as r5
    r5.log = lambda *a: None
    return r5.load_rl1() if coll == "RL-1" else r5.load_rl2()


def domain_of(coll, name):
    return name.split("_")[0] if coll == "RL-1" else name.split("_")[1]


def algo_of(coll, name):
    return name.rsplit("_", 1)[1] if coll == "RL-1" else name.split("_")[0]


def emax(k):
    """E[max of k independent standard normals]."""
    return quad(lambda x: x * k * stats.norm.pdf(x) * stats.norm.cdf(x) ** (k - 1), -12, 12)[0]


def emax2(k):
    """E[(max of k independent standard normals)^2]."""
    return quad(lambda x: x * x * k * stats.norm.pdf(x) * stats.norm.cdf(x) ** (k - 1), -12, 12)[0]


def blom(k):
    """Blom's approximation to emax(k)."""
    return float(stats.norm.ppf((k - 0.375) / (k + 0.25)))


def rank_weights(C, k):
    """w[j] = P(the configuration at descending rank j of C is the best of a uniformly random k-subset)."""
    w = np.zeros(C); w[0] = k / C
    for j in range(1, C - k + 1): w[j] = w[j - 1] * (C - j - k + 1) / (C - j)
    return w


def tie_order(score, rng, tol):
    """Descending order of each row of score (R x C); ties (after rounding to tol) in uniformly random order."""
    q = np.round(np.asarray(score, float) / tol) if tol > 0 else np.asarray(score, float)
    return np.lexsort((rng.random(q.shape), -q), axis=1)


def winner_expect(score, values, ks, rng, tol):
    """score: (R, C). values: dict name -> (R, C). Returns {k: {name: (R,)}}: expectation over a uniformly random
    k-subset of values[winner], the winner being the largest score with ties broken at random (tie_order)."""
    R, C = score.shape; order = tie_order(score, rng, tol)
    sv = {a: np.take_along_axis(v, order, 1) for a, v in values.items()}
    return {k: {a: v @ rank_weights(C, k) for a, v in sv.items()} for k in ks if k <= C}


def winner_dist(score, values, k, rng, tol):
    """As winner_expect, but returns the weighted sample itself: (weights (R*C,), {name: (R*C,)}), for quantiles."""
    R, C = score.shape; order = tie_order(score, rng, tol); w = np.tile(rank_weights(C, k) / R, R)
    return w, {a: np.take_along_axis(v, order, 1).ravel() for a, v in values.items()}


def wquantile(x, w, qs):
    ok = np.isfinite(x) & (w > 0); x, w = x[ok], w[ok]
    if x.size == 0: return [float("nan")] * len(qs)
    o = np.argsort(x); x, w = x[o], w[o]; cw = np.cumsum(w) / w.sum()
    return [float(x[min(np.searchsorted(cw, q), x.size - 1)]) for q in qs]


def anova1(X):
    """One-way ANOVA of a (C, S) array (configurations x seeds): MSB, MSW, between- and within-configuration variance
    components, reliability of one run (intraclass correlation, negative component set to zero)."""
    C, S = X.shape; m = X.mean(1); msw = float(X.var(1, ddof=1).mean()); msb = float(S * m.var(ddof=1))
    sb = max((msb - msw) / S, 0.0); r = sb / (sb + msw) if sb + msw > 0 else float("nan")
    return {"msb": msb, "msw": msw, "sb2": sb, "sw2": msw, "icc": r}


def anova2(X):
    """Two-way ANOVA without replication (configuration x seed index)."""
    C, S = X.shape; g = X.mean(); a = X.mean(1) - g; b = X.mean(0) - g; e = X - g - a[:, None] - b[None, :]
    ms_cfg = S * (a ** 2).sum() / (C - 1); ms_seed = C * (b ** 2).sum() / (S - 1); ms_err = (e ** 2).sum() / ((C - 1) * (S - 1))
    v_seed = (ms_seed - ms_err) / C; v_cfg = (ms_cfg - ms_err) / S
    within = max(v_seed, 0.0) + ms_err
    return {"ms_cfg": float(ms_cfg), "ms_seed": float(ms_seed), "ms_err": float(ms_err), "F_seed": float(ms_seed / ms_err) if ms_err > 0 else float("nan"),
            "v_seed": float(v_seed), "v_cfg": float(v_cfg), "seed_share_of_within": float(max(v_seed, 0.0) / within) if within > 0 else float("nan"),
            "icc_oneway": anova1(X)["icc"], "icc_consistency": float(max(v_cfg, 0.0) / (max(v_cfg, 0.0) + ms_err)) if ms_err + max(v_cfg, 0) > 0 else float("nan")}


def cboot(values, clusters, stat=np.nanmedian, B=4000, seed=6):
    """Percentile bootstrap of stat over landscapes with whole clusters resampled. Returns (point, lo, hi)."""
    v = np.asarray(values, float); cl = np.asarray(clusters); uniq = sorted(set(cl)); groups = [np.flatnonzero(cl == u) for u in uniq]
    rng = np.random.default_rng(seed); bs = np.empty(B)
    for b in range(B):
        bs[b] = stat(v[np.concatenate([groups[i] for i in rng.integers(0, len(uniq), len(uniq))])])
    return float(stat(v)), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def clopper(x, n, level=0.95):
    """Exact (Clopper-Pearson) binomial interval for x successes of n."""
    a = (1 - level) / 2
    lo = 0.0 if x == 0 else float(stats.beta.ppf(a, x, n - x + 1)); hi = 1.0 if x == n else float(stats.beta.ppf(1 - a, x + 1, n - x))
    return lo, hi


def signtest(x, n):
    return float(stats.binomtest(int(x), int(n), 0.5).pvalue) if n > 0 else float("nan")


def q3(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [50, 25, 75])] if v.size else [float("nan")] * 3


def fq(v, fmt="%.2f"):
    m, lo, hi = q3(v); return (fmt + " (" + fmt + " to " + fmt + ")") % (m, lo, hi)


def fci(t, fmt="%.2f"):
    return (fmt + " [" + fmt + ", " + fmt + "]") % tuple(t)


def md(log, header, rows):
    log("| " + " | ".join(str(h) for h in header) + " |"); log("|" + "---|" * len(header))
    for r in rows: log("| " + " | ".join(str(x) for x in r) + " |")


def jsonable(o):
    if isinstance(o, dict): return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray): return jsonable(o.tolist())
    if isinstance(o, (np.floating, np.integer, np.bool_)): return o.item()
    return o


# ------------------------------------------------------------------------------------------------ kernels
HGRID = np.concatenate([[-np.inf], np.arange(-60.0, 60.0001, 0.02), [np.inf]])     # bins for histograms of ratios


def inflation_kernel(Y, sel, tru, ks, rng, tol, chunk=200, hist_ks=()):
    """Winner's selection-seed mean minus its mean on held-out seeds, and the scales of analysis B.
    Y: (C, S). sel: (M, n) seed indices shared by all configurations, or (M, C, n) with every configuration's own
    selection seeds. tru: (M, nt) truth seed indices (shared). Returns ({k: {name: (M,)}}, {name: (M,)} per-case
    quantities that do not depend on the winner, {k: {name: histogram}}).
    Per winner: d = selection mean - truth mean; s_held = SD of its nt truth seeds; se = SD of its n selection seeds
    / sqrt(n) (the standard error a practitioner would compute); r_se = d / se and r_held = d / s_held where the
    denominator is above tol (ok_se, ok_held flag those cases; inf_se flags se <= tol with |d| > tol)."""
    C, S = Y.shape; M = len(sel); n = sel.shape[-1]; nt = tru.shape[1]; ar = np.arange(C)
    out = {k: {} for k in ks if k <= C}; per = {"gap": [], "sd_held_pooled": []}; hist = {k: {"r_se": 0.0, "r_held": 0.0} for k in hist_ks}
    for c0 in range(0, M, chunk):
        s = sel[c0:c0 + chunk]; t = tru[c0:c0 + chunk]; m = len(s)
        Ys = Y[:, s].transpose(1, 0, 2) if s.ndim == 2 else Y[ar[None, :, None], s]          # (m, C, n)
        Yt = Y[:, t].transpose(1, 0, 2)                                                      # (m, C, nt)
        X = Ys.mean(2); T = Yt.mean(2); d = X - T
        sh = Yt.std(2, ddof=1) if nt > 1 else np.full((m, C), np.nan)
        se = Ys.std(2, ddof=1) / math.sqrt(n) if n > 1 else np.full((m, C), np.nan)
        vals = {"d": d, "d2": d * d, "truth": T}
        if nt > 1:
            okh = sh > tol; vals.update({"s_held": sh, "s_held2": sh * sh, "ok_held": okh.astype(float), "r_held": np.where(okh, d / np.where(okh, sh, 1.0), 0.0)})
        if n > 1:
            oks = se > tol; vals.update({"se": se, "se2": se * se, "ok_se": oks.astype(float), "r_se": np.where(oks, d / np.where(oks, se, 1.0), 0.0),
                                         "inf_se": (~oks & (np.abs(d) > tol)).astype(float)})
        order = tie_order(X, rng, tol); sv = {a: np.take_along_axis(v, order, 1) for a, v in vals.items()}
        for k in out:
            w = rank_weights(C, k)
            for a, v in sv.items(): out[k].setdefault(a, []).append(v @ w)
            if k in hist:
                ww = np.broadcast_to(w, (m, C)).ravel()
                for a, den, ok in (("r_se", "se", "ok_se"), ("r_held", "s_held", "ok_held")):
                    if a not in sv: continue
                    dd = sv["d"].ravel(); okk = sv[ok].ravel() > 0
                    r = np.where(okk, sv[a].ravel(), np.where(dd > tol, np.inf, np.where(dd < -tol, -np.inf, 0.0)))
                    idx = np.clip(np.searchsorted(HGRID, r, side="right") - 1, 0, len(HGRID) - 1)
                    hist[k][a] = hist[k][a] + np.bincount(idx, weights=ww, minlength=len(HGRID))
        per["gap"].append(np.percentile(T, 95, axis=1) - np.median(T, axis=1))
        per["sd_held_pooled"].append(np.sqrt((sh ** 2).mean(1)) if nt > 1 else np.full(m, np.nan))
    return {k: {a: np.concatenate(v) for a, v in d_.items()} for k, d_ in out.items()}, {a: np.concatenate(v) for a, v in per.items()}, hist


def hist_quantiles(h, qs=(0.25, 0.5, 0.75)):
    """Quantiles of a histogram on HGRID (value = left edge of the bin; -inf / +inf bins give -inf / +inf)."""
    cw = np.cumsum(h) / h.sum(); return [float(HGRID[min(np.searchsorted(cw, q), len(HGRID) - 1)]) for q in qs]


def hist_tail(h, thr):
    """P(value > thr) and P(value < -thr)."""
    return float(h[HGRID >= thr - 1e-9].sum() / h.sum()), float(h[HGRID < -thr - 1e-9].sum() / h.sum())


TCRIT = {}


def tcrit(df):
    if df not in TCRIT: TCRIT[df] = float(stats.t.ppf(0.975, df))
    return TCRIT[df]


def report_kernel(Yp, ks, ns, ms, rng, tol, npool=20):
    """The two-stage reporting protocol on one block of repetitions.
    Yp: (R, C, L) values; along the last axis, slots [0, npool) are a configuration's non-truth seeds in the order it
    uses them and slots [npool, L) are the truth seeds. A search on n seeds uses slots [0, n); the m fresh seeds of the
    winner are slots [n, n + m); the comparison interval 'without selection' uses slots [n, 2n).
    Returns ({(k, n): {name: (R,)}}, gap (R,)), names:
      e_naive, q_naive (error and squared error of the naive report against the truth mean), e_fresh{m}, q_fresh{m},
      e_pool{m}, q_pool{m}; the same squared errors divided by the repetition's gap^2 (suffix _g) and the errors
      divided by the gap (b_..._g); coverage of nominal 95% t-intervals: c_sel (the n selection seeds), c_unsel (n
      fresh seeds), c_fresh{m}, c_pool{m}; z_sel, z_unsel = zero-width shares; s_truth, s_truth2 (SD and variance of
      the winner's truth seeds), s_sel (SD of its selection seeds), tnoise = s_truth2 / (number of truth seeds),
      truth, quality = (truth - median truth) / gap, rank = percentile rank of the winner's truth."""
    R, C, L = Yp.shape; nt = L - npool; Yt = Yp[:, :, npool:]; T = Yt.mean(2); st2 = Yt.var(2, ddof=1)
    gap = np.percentile(T, 95, axis=1) - np.median(T, axis=1); g = (gap + 1e-12)[:, None]; med = np.median(T, axis=1)[:, None]
    rank = (stats.rankdata(T, axis=1) - 1) / (C - 1)
    out = {}
    for n in ns:
        Xs = Yp[:, :, :n]; x = Xs.mean(2); ssel = Xs.std(2, ddof=1) if n > 1 else np.full((R, C), np.nan)
        e = x - T; vals = {"e_naive": e, "q_naive": e * e, "b_naive_g": e / g, "q_naive_g": (e / g) ** 2, "s_truth": np.sqrt(st2), "s_truth2": st2, "s_sel": ssel, "s_sel2": ssel ** 2,
                           "tnoise": st2 / nt, "tnoise_g": st2 / nt / g ** 2, "truth": T, "quality": (T - med) / g, "rank": rank}
        if n > 1:
            hw = tcrit(n - 1) * ssel / math.sqrt(n); vals["c_sel"] = (np.abs(e) <= hw + tol).astype(float); vals["z_sel"] = (hw <= tol).astype(float); vals["hw_sel"] = hw
            if 2 * n <= npool:
                U = Yp[:, :, n:2 * n]; hu = tcrit(n - 1) * U.std(2, ddof=1) / math.sqrt(n)
                vals["c_unsel"] = (np.abs(U.mean(2) - T) <= hu + tol).astype(float); vals["z_unsel"] = (hu <= tol).astype(float); vals["hw_unsel"] = hu
        for m in ms:
            if n + m > npool: continue
            F = Yp[:, :, n:n + m]; f = F.mean(2); ef = f - T; P = Yp[:, :, :n + m]; ep = P.mean(2) - T
            vals.update({f"e_fresh{m}": ef, f"q_fresh{m}": ef * ef, f"b_fresh{m}_g": ef / g, f"q_fresh{m}_g": (ef / g) ** 2,
                         f"e_pool{m}": ep, f"q_pool{m}": ep * ep, f"b_pool{m}_g": ep / g, f"q_pool{m}_g": (ep / g) ** 2})
            if m > 1:
                hf = tcrit(m - 1) * F.std(2, ddof=1) / math.sqrt(m); vals[f"c_fresh{m}"] = (np.abs(ef) <= hf + tol).astype(float)
            hp = tcrit(n + m - 1) * P.std(2, ddof=1) / math.sqrt(n + m); vals[f"c_pool{m}"] = (np.abs(ep) <= hp + tol).astype(float)
        order = tie_order(x, rng, tol); sv = {a: np.take_along_axis(v, order, 1) for a, v in vals.items()}
        for k in ks:
            if k > C: continue
            w = rank_weights(C, k); out[(k, n)] = {a: v @ w for a, v in sv.items()}
    return out, gap


def shared_block(Y, R, rng, npool=20):
    """Real data, shared seed indices (the design used so far): one permutation of the S seeds per repetition, the same
    for every configuration. Returns (R, C, S)."""
    S = Y.shape[1]; perm = rng.permuted(np.tile(np.arange(S), (R, 1)), axis=1)
    return Y[:, perm].transpose(1, 0, 2)


def indep_block(Y, R, rng, npool=20):
    """Real data, selection and fresh seeds drawn independently per configuration: the truth seeds (last S - npool of
    one permutation per repetition) are shared; each configuration then orders the npool non-truth seeds with its own
    random permutation."""
    C, S = Y.shape; perm = rng.permuted(np.tile(np.arange(S), (R, 1)), axis=1)
    own = np.argsort(rng.random((R, C, npool)), axis=2); idx = np.concatenate([np.take_along_axis(np.broadcast_to(perm[:, None, :npool], (R, C, npool)), own, 2),
                                                                             np.broadcast_to(perm[:, None, npool:], (R, C, S - npool))], 2)
    return Y[np.arange(C)[None, :, None], idx]


class Acc:
    """Accumulates (R,) vectors per key over blocks; gives means and batch-based Monte Carlo standard errors."""
    def __init__(self): self.d = {}
    def add(self, key, v): self.d.setdefault(key, []).append(np.asarray(v, float))
    def vec(self, key): return np.concatenate(self.d[key])
    def mean(self, key): return float(self.vec(key).mean())
    def batches(self, key, nb=20): return np.array([x.mean() for x in np.array_split(self.vec(key), nb)])
    def mcse(self, key, nb=20): b = self.batches(key, nb); return float(b.std(ddof=1) / math.sqrt(nb))
