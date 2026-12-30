"""Shared kernel for the rev8_*.py analyses. Imports rev6_common unchanged.

Question: does selection inflation ever change a conclusion (a ranking, a "significant" difference, the size of a
reported advantage), when two tuned methods are compared the way papers compare them?

Conventions (those of rev6_common, so that the numbers can be set beside Tables 2 to 5 of an early draft of the paper)
  landscape   C x S array of final returns after the floor rule (rev6_common.load).
  search      best of k configurations by the mean of n selection seeds; every configuration of one search is scored on
              the same seed indices; an explicit Monte Carlo loop (the k configurations are drawn, not integrated out,
              because the statistics here depend on TWO winners jointly).
  nesting     one repetition draws KMAX = 16 configurations per search; the search of size k uses the first k of them
              (a uniformly random k-subset). Cells with different k therefore share draws and are positively
              correlated; each cell's marginal distribution is exact.
  TIES        scores are rounded to 1e-9 of the landscape's range, then the maximum is chosen uniformly at random among
              the tied configurations with a seeded generator (the rev6 rule). The SIGN of a difference between two
              winners is drawn at random (seeded) when the difference is within 1e-9 of the pair's range.
  seeds       one permutation of the S seeds per repetition: the first NPOOL are "non-truth", the rest are TRUTH seeds
              and are used for nothing else. Each search orders the non-truth seeds with its own permutation: its
              selection seeds are the first n, the FRESH seeds of its winner the next n. So selection, reporting
              (fresh) and truth seeds are disjoint for every winner. RL-1: NPOOL 5, 5 truth seeds (fresh seeds exist for
              n = 1 only); RL-2: NPOOL 20, 30 truth seeds (the layout of Sections 4 and 5).
  reports     naive  = winner's mean on its n selection seeds (what is usually published)
              fresh  = its mean on n fresh seeds
              pooled = its mean on the 2n selection and fresh seeds
              defl   = naive minus the cell's expected inflation (an oracle shift by one constant per landscape and
                       cell; it isolates the consequence of the BIAS from that of the noise; not a usable estimator)
  truth       the winner's mean on the truth seeds. The truth is itself noisy (5 or 30 seeds); `floor` is the share of
              comparisons in which two disjoint halves of the truth seeds disagree about the ranking.
  test        Welch's t-test, two-sided, at 0.05, on the seeds of the report in question. If both winners have zero
              variance the result is called significant when the two scores differ (p = 0) and not otherwise.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import math, sys
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True
if "pilots" not in sys.path: sys.path.insert(0, "pilots")
import rev6_common as c6

KMAX = 16
KS = (4, 8, 16)
NS = (1, 3, 5)
NPOOL = {"RL-1": 5, "RL-2": 20}
NB = 20                                  # batches for Monte Carlo standard errors
MARGINS = (0.1, 0.25, 0.5)               # "practically equal": |true difference| below this many top-quarter seed SDs
MAIN_MARGIN = 0.25


def tol_of(Y):
    return c6.TIE_REL * float(np.ptp(Y)) if np.ptp(Y) > 0 else 0.0


def units(Y):
    """Per-landscape scales: pooled seed SD (root mean within-configuration variance, all configurations) and
    top-quarter seed SD (the same over the C // 4 best configurations by the all-seed mean; rev5_regret's sd_top)."""
    v = Y.var(1, ddof=1); m = Y.mean(1); top = np.argsort(-m, kind="stable")[: Y.shape[0] // 4]
    return {"s_pool": float(np.sqrt(v.mean())), "s_top": float(np.sqrt(v[top].mean())), "range": float(np.ptp(Y)),
            "icc": c6.anova1(Y)["icc"]}


def _rec(g, t, n):
    """Record of one configuration per repetition. g: (m, NPOOL) its non-truth seeds in the order it uses them;
    t: (m, nt) its truth seeds."""
    npool = g.shape[1]; nt = t.shape[1]; h = nt // 2
    r = {"x": g[:, :n].mean(1), "t": t.mean(1), "vt": t.var(1, ddof=1), "t1": t[:, :h].mean(1), "t2": t[:, h:].mean(1)}
    r["v"] = g[:, :n].var(1, ddof=1) if n > 1 else np.full(len(g), np.nan)
    if 2 * n <= npool:
        r["f"] = g[:, n:2 * n].mean(1); r["vf"] = g[:, n:2 * n].var(1, ddof=1) if n > 1 else np.full(len(g), np.nan)
        r["p"] = g[:, :2 * n].mean(1); r["vp"] = g[:, :2 * n].var(1, ddof=1)
    return r


def simulate(Y, R, rng, npool, n_groups=1, defaults=None, ks=KS, ns=NS, chunk=2000):
    """R repetitions on one landscape.
    Returns (groups, defs): groups[g][(k, n)] = record of the winner of search g (dict of (R,) arrays, plus 'c' the
    winner's configuration index); defs[name][n] = record of a default configuration.
    The n_groups searches of one repetition draw DISJOINT sets of KMAX configurations and share the truth seeds.
    defaults: {name: array of candidate configuration indices}; one is drawn uniformly per repetition, is excluded
    from every search of that repetition, and is scored on its own ordering of the non-truth seeds."""
    C, S = Y.shape; tol = tol_of(Y); defaults = defaults or {}; need = n_groups * KMAX
    groups = [{(k, n): {} for k in ks for n in ns} for _ in range(n_groups)]; defs = {a: {n: {} for n in ns} for a in defaults}

    def push(store, rec):
        for a, v in rec.items(): store.setdefault(a, []).append(v)

    for c0 in range(0, R, chunk):
        m = min(chunk, R - c0); rows = np.arange(m)
        perm = rng.permuted(np.tile(np.arange(S), (m, 1)), axis=1); nontruth, truth = perm[:, :npool], perm[:, npool:]
        u = rng.random((m, C)); dsel = {}
        for a, cand in defaults.items():
            d = rng.choice(np.asarray(cand), m); dsel[a] = d; u[rows, d] = 2.0                 # never among the smallest
        idx = np.argpartition(u, need, axis=1)[:, :need]
        cfg = np.take_along_axis(idx, np.argsort(np.take_along_axis(u, idx, 1), axis=1), 1)    # uniformly random order
        for g in range(n_groups):
            cg = cfg[:, g * KMAX:(g + 1) * KMAX]; so = rng.permuted(nontruth, axis=1)
            G = Y[cg[:, :, None], so[:, None, :]]                                              # (m, KMAX, npool)
            for n in ns:
                q = np.round(G[:, :, :n].mean(2) / tol) if tol > 0 else G[:, :, :n].mean(2); key = rng.random((m, KMAX))
                for k in ks:
                    qq = q[:, :k]; w = np.argmax(np.where(qq == qq.max(1, keepdims=True), key[:, :k], -1.0), 1)
                    cw = cg[rows, w]; rec = _rec(G[rows, w], Y[cw[:, None], truth], n); rec["c"] = cw
                    push(groups[g][(k, n)], rec)
        for a, d in dsel.items():
            so = rng.permuted(nontruth, axis=1); gd = Y[d[:, None], so]; td = Y[d[:, None], truth]
            for n in ns:
                rec = _rec(gd, td, n); rec["c"] = d; push(defs[a][n], rec)
    cat = lambda st: {a: np.concatenate(v) for a, v in st.items()}
    return [{key: cat(st) for key, st in g.items()} for g in groups], {a: {n: cat(st) for n, st in dn.items()} for a, dn in defs.items()}


def sgn(d, tol, rng):
    """+1 / -1; a difference within tol is a tie and gets a random sign."""
    s = np.where(d > tol, 1, np.where(d < -tol, -1, 0)); z = s == 0
    if z.any(): s = np.where(z, rng.choice(np.array([-1, 1]), size=s.shape), s)
    return s


def welch(d, va, vb, na, nb, tol):
    """Two-sided Welch test at 0.05 of a difference d between means of na and nb seeds with sample variances va, vb.
    Returns a boolean array. Zero pooled standard error: significant iff |d| > tol."""
    a = va / na; b = vb / nb; se2 = a + b; ok = se2 > tol * tol
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.abs(d) / np.sqrt(np.where(ok, se2, 1.0))
        df = np.where(ok, se2 ** 2 / np.where(ok, a * a / (na - 1) + b * b / (nb - 1), 1.0), 1.0)
        p = 2 * stats.t.sf(t, df)
    return np.where(ok, p < 0.05, np.abs(d) > tol)


def bm(v):
    """[mean, Monte Carlo standard error from NB batches] of a per-repetition array."""
    v = np.asarray(v, float); b = np.array([x.mean() for x in np.array_split(v, NB)])
    return [float(v.mean()), float(b.std(ddof=1) / math.sqrt(NB))]


def ratio(num, den):
    """[ratio of means, Monte Carlo standard error from NB batch ratios]."""
    num = np.asarray(num, float); den = np.asarray(den, float); dm = den.mean()
    if not np.isfinite(dm) or dm == 0: return [float("nan"), float("nan")]
    bn = np.array([x.mean() for x in np.array_split(num, NB)]); bd = np.array([x.mean() for x in np.array_split(den, NB)])
    with np.errstate(divide="ignore", invalid="ignore"): br = bn / bd
    return [float(num.mean() / dm), float(np.nanstd(br, ddof=1) / math.sqrt(NB))]


def compare(a, b, na, nb, tol, s_unit, rng, margins=MARGINS):
    """Compare winner a (reported on na seeds) with winner b (nb seeds). Positive differences favour a.
    Returns {name: [mean, mcse]}; names carry the report (naive / fresh / pooled / defl) where they depend on it.
      flip_R        P(reported ranking != ranking by truth)                     (ties at random)
      tie_R         P(the two reported scores are equal)
      win_R, win_true   P(a is reported ahead), P(a is truly ahead)
      falsewin_R    P(a reported ahead and truly behind);  falseloss_R the reverse
      sig_R         P(Welch test significant);  sigA_R: significant with a ahead;  sigB_R: with b ahead
      sigwrong_R    P(significant and the reported direction is not the true one)
      signull{m}_R  P(significant and |true difference| < m top-quarter seed SDs)
      sigbad{m}_R   P(significant and (wrong direction or within that margin))
      sigAbad{m}_R  P(significant with a ahead, and a truly behind or within the margin)
      gaperr_R      E[reported difference - true difference]                    (raw units; the bias of the GAP)
      over_R        P(reported difference - true difference > 0);  over1se_R: by more than the test's standard error
      d_R, d_true   E[reported difference], E[true difference];  absd_true = E|true difference|
      se_R          E[standard error of the reported difference]                (the error bar of the gap)
      infl_a, infl_b  E[naive - truth] of each winner (its own inflation);  floor: truth-noise floor of flip
      within{m}     P(|true difference| < m top-quarter seed SDs)"""
    o = {}; dt = a["t"] - b["t"]; sT = sgn(dt, tol, rng); ia = a["x"] - a["t"]; ib = b["x"] - b["t"]
    o["d_true"] = bm(dt); o["absd_true"] = bm(np.abs(dt)); o["win_true"] = bm(sT > 0); o["tie_true"] = bm(np.abs(dt) <= tol)
    o["infl_a"] = bm(ia); o["infl_b"] = bm(ib); o["truth_a"] = bm(a["t"]); o["truth_b"] = bm(b["t"])
    o["floor"] = bm(sgn(a["t1"] - b["t1"], tol, rng) != sgn(a["t2"] - b["t2"], tol, rng))
    o["s_held_a"] = bm(np.sqrt(a["vt"])); o["s_held_b"] = bm(np.sqrt(b["vt"])); o["vt_a"] = bm(a["vt"]); o["vt_b"] = bm(b["vt"])
    for mg in margins: o[f"within{mg}"] = bm(np.abs(dt) < mg * s_unit)
    reps = [("naive", a["x"] - b["x"], a["v"], b["v"], na, nb), ("defl", a["x"] - b["x"] - (ia.mean() - ib.mean()), None, None, na, nb)]
    if "f" in a and "f" in b:
        reps += [("fresh", a["f"] - b["f"], a["vf"], b["vf"], na, nb), ("pooled", a["p"] - b["p"], a["vp"], b["vp"], 2 * na, 2 * nb)]
    for R, d, va, vb, ma, mb in reps:
        s = sgn(d, tol, rng); wrong = s != sT
        o[f"flip_{R}"] = bm(wrong); o[f"tie_{R}"] = bm(np.abs(d) <= tol); o[f"win_{R}"] = bm(s > 0)
        o[f"falsewin_{R}"] = bm((s > 0) & (sT < 0)); o[f"falseloss_{R}"] = bm((s < 0) & (sT > 0))
        o[f"gaperr_{R}"] = bm(d - dt); o[f"d_{R}"] = bm(d); o[f"over_{R}"] = bm(d - dt > tol); o[f"absgaperr_{R}"] = bm(np.abs(d - dt))
        if va is None or min(ma, mb) < 2: continue
        se = np.sqrt(va / ma + vb / mb); sig = welch(d, va, vb, ma, mb, tol)
        o[f"se_{R}"] = bm(se); o[f"zero_se_{R}"] = bm(se <= tol); o[f"over1se_{R}"] = bm(d - dt > se + tol)
        o[f"sig_{R}"] = bm(sig); o[f"sigA_{R}"] = bm(sig & (s > 0)); o[f"sigB_{R}"] = bm(sig & (s < 0)); o[f"sigwrong_{R}"] = bm(sig & wrong)
        o[f"gaperr_in_se_{R}"] = ratio(d - dt, se)
        for mg in margins:
            near = np.abs(dt) < mg * s_unit
            o[f"signull{mg}_{R}"] = bm(sig & near); o[f"sigbad{mg}_{R}"] = bm(sig & (wrong | near)); o[f"sigAbad{mg}_{R}"] = bm(sig & (s > 0) & ((sT < 0) | near))
    return o


def pair_unit(ua, ub, key="s_top"):
    """Root mean square of the two landscapes' scale."""
    return math.sqrt((ua[key] ** 2 + ub[key] ** 2) / 2)


def boot(values, clusters=None, stat=np.nanmedian, B=4000, seed=8):
    """(point, lo, hi): percentile bootstrap with whole clusters (environments) resampled; clusters None = one value
    per environment."""
    v = np.asarray(values, float)
    return c6.cboot(v, np.arange(len(v)) if clusters is None else clusters, stat=stat, B=B, seed=seed)
