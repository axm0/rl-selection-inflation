"""Fresh seeds at fair sizes, and the conditionally unbiased two-stage estimator.

Run from the project root:  python -I -B pilots/rev5_fresh_seeds.py
Writes pilots/out/rev5_fresh_seeds.json and pilots/out/rev5_fresh_seeds.log.

Setting (RL-2, as arl_shrink_v2.py / arl_comparators.py): a search draws k configurations at random, scores each on n
selection seeds and selects the best mean.  Target: the selected configuration's true mean, taken from held-out seeds.
Errors are in units of (95th percentile - median) of the held-out configuration means, per repetition, as in
arl_shrink_v2.run.  Loader and floor rule: arl_shrink_v2.load_rl2.  File list: rl2_files.rl2_files.

Seed split per repetition (a fresh random permutation of the 50 seeds; all three parts disjoint):
  part A (main grid, coverage):  selection = first 5 (n = 3 uses the first 3 of them), fresh = next 15 (m uses the
           first m), truth = last 30.  A second truth from the first 25 of those 30 is scored alongside, because the
           original analysis used 25 (10 selection + 15 fresh + 25 truth); that variant is what is compared with the original analysis.
  part B (equal cost):           selection = first n, fresh = next m (n + m <= 36), truth = last 14, the same 14 for
           every allocation.  Unit there is the landscape's (95th percentile - median) of the 50-seed means, a constant.

Estimators of the winner's true mean (xbar1 = its mean on n selection seeds, ybar = its mean on m fresh seeds):
  naive         xbar1
  shrink        arl_shrink_v2.shrink (empirical Bayes toward the grand mean of the k searched configurations)
  fresh         ybar
  pooled        (n xbar1 + m ybar) / (n + m)
  shrink_fresh  (n shrink + m ybar) / (n + m)
  ivw           inverse-variance combination of shrink and ybar; var(shrink) = B s_e^2 / n (its posterior variance, the
                quantity arl_shrink_v2 uses for its interval), var(ybar) = s_e^2 / m, s_e^2 = pooled within-configuration
                variance of the search.  Algebraically the normal-normal posterior mean given all n + m seeds.
  ivw_fv        same, but var(ybar) = (sample variance of the m fresh seeds) / m           [declared variant]
  cu            conditionally unbiased two-stage estimator (UMVCUE; Cohen & Sackrowitz 1989 for equal stage sizes,
                Bowden & Glimm 2008 for unequal), known-variance form with sigma^2 = s_e^2 plugged in:
                    Z = (n xbar1 + m ybar) / (n + m),   W = sqrt(n (n + m) / m) (Z - xbar2) / sigma,
                    cu = Z - sigma sqrt(n / (m (n + m))) phi(W) / Phi(W),
                xbar2 = second-largest selection mean among the k.  (Derivation: E[ybar | Z, xbar1 > xbar2].)
  cu_own        same with sigma^2 = sample variance of the winner's own n + m seeds        [declared variant]
Intervals (nominal 95%): t on the m fresh seeds; t on the n + m pooled seeds; for cu the exact conditional interval
obtained by inverting the distribution of Z given xbar1 > xbar2 (equal tails), known-variance form with the same
plug-in sigma.  No estimator, split or tolerance in this file was changed after seeing RL-2 results.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import json, os, time, traceback
import numpy as np
from scipy import special, stats
from scipy.interpolate import CubicSpline
import arl_shrink_v2 as a2

T0 = time.time()
LOG = []
KS, NS, MS = (4, 8, 16, 64), (3, 5), (3, 5, 10, 15)
MALL = tuple(range(1, 16))
R, NB = 20000, 20            # part A: repetitions per landscape, batches for Monte Carlo error (1,000 per batch)
R_EC, NB_EC = 10000, 20      # part B
R_SIM = 200000               # simulation check, per scenario
SEED_MAIN, SEED_SIM, SEED_EC, SEED_BOOT = 505, 506, 507, 5
NSEL, NFRESH, NTRUTH, NTRUTH_ALT = 5, 15, 30, 25
EC_TRUTH = 14
EC_KS, EC_TOTALS = (4, 8, 16, 32), (43, 55, 95)
FULL = ("shrink_fresh", "ivw", "ivw_fv", "cu", "cu_own")
ZC = stats.norm.ppf(0.975)
TOL = 1e-9                   # interval membership tolerance, in error units
OUT = "pilots/out/rev5_fresh_seeds"
if len(sys.argv) > 2 and sys.argv[1] == "--smoke":      # quick check of the code path; not the reported run
    R, R_EC, R_SIM, OUT = 2000, 1000, 20000, sys.argv[2]


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


# ---------------------------------------------------------------------------------------------------- estimators
def mills(w):
    """phi(w) / Phi(w), stable in both tails."""
    with np.errstate(over="ignore", divide="ignore"):
        return np.sqrt(2 / np.pi) / special.erfcx(-w / np.sqrt(2))


def umvcue(xbar1, xbar2, ybar, n, m, sigma, alt=False):
    z = (n * xbar1 + m * ybar) / (n + m)
    sig = np.maximum(sigma, 1e-9 * (1 + np.abs(z)))
    w = np.sqrt(n * (n + m) / m) * (z - xbar2) / sig
    if alt:   # the inverted coefficient with a plus sign, as one secondary transcription had it; simulation check only
        return z + sig * np.sqrt(m / (n * (n + m))) * mills(w)
    return z - sig * np.sqrt(n / (m * (n + m))) * mills(w)


_GLX, _GLW = np.polynomial.legendre.leggauss(48)
_Q, _WQ = (_GLX + 1) / 2, _GLW / 2


def cond_cdf(zp, mup, n, m):
    """P(Z' <= zp | X' > 0): X' ~ N(mup, 1) truncated to X' > 0, Y' ~ N(mup, n / m), Z' = (n X' + m Y') / (n + m).
    Standardised units: (value - xbar2) sqrt(n) / sigma."""
    zp = np.asarray(zp, float)[..., None]; mup = np.asarray(mup, float)[..., None]
    xq = mup - special.ndtri_exp(np.log1p(-_Q) + special.log_ndtr(mup))
    return (special.ndtr((((n + m) * zp - n * xq) / m - mup) * np.sqrt(m / n)) * _WQ).sum(-1)


_TABS = {}


def ci_table(n, m):
    """Equal-tailed conditional limits for mu' as functions of z', tabulated and splined."""
    if (n, m) in _TABS: return _TABS[(n, m)]
    g = np.arange(-60.0, 25.0001, 0.05); s = np.sqrt(n / (n + m))

    def solve(target, hi):
        lo = hi - 1.0
        for _ in range(40):
            bad = cond_cdf(g, lo, n, m) < target
            if not bad.any(): break
            lo = np.where(bad, hi - 2 * (hi - lo), lo)
        for _ in range(46):
            mid = (lo + hi) / 2; up = cond_cdf(g, mid, n, m) >= target      # the cdf decreases in mu
            lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
        return (lo + hi) / 2
    L = solve(0.975, g - ZC * s); U = solve(0.025, g + ZC * s)
    tab = dict(g=g, s=s, L=CubicSpline(g, L), U=CubicSpline(g, U), L0=L[0], U0=U[0],
               slL=(L[1] - L[0]) / (g[1] - g[0]), slU=(U[1] - U[0]) / (g[1] - g[0]),
               endgap=float(max(abs(L[-1] - (g[-1] - ZC * s)), abs(U[-1] - (g[-1] + ZC * s)))))
    _TABS[(n, m)] = tab
    return tab


def cu_interval(xbar1, xbar2, ybar, n, m, sigma):
    tab = ci_table(n, m); z = (n * xbar1 + m * ybar) / (n + m)
    sig = np.maximum(sigma, 1e-9 * (1 + np.abs(z))); zp = (z - xbar2) * np.sqrt(n) / sig
    g = tab["g"]; zc = np.clip(zp, g[0], g[-1]); lo = tab["L"](zc); hi = tab["U"](zc)
    left = zp < g[0]; right = zp > g[-1]
    lo = np.where(left, tab["L0"] + tab["slL"] * (zp - g[0]), np.where(right, zp - ZC * tab["s"], lo))
    hi = np.where(left, tab["U0"] + tab["slU"] * (zp - g[0]), np.where(right, zp + ZC * tab["s"], hi))
    return xbar2 + lo * sig / np.sqrt(n), xbar2 + hi * sig / np.sqrt(n)


def search(X):
    """X: (R, k, n) selection scores.  Everything the report needs from the search."""
    Rr, k, n = X.shape; mu = X.mean(2); pick = np.argmax(mu, 1); ar = np.arange(Rr)
    naive = mu[ar, pick]; xbar2 = np.partition(mu, k - 2, axis=1)[:, k - 2]
    s2 = X.var(2, ddof=1).mean(1) if n > 1 else np.full(Rr, np.nan)
    se2 = s2 / n; sc2 = np.maximum(mu.var(1, ddof=1) - se2, 0.0); B = sc2 / (sc2 + se2 + 1e-12)
    gm = mu.mean(1); shrink = gm + B * (naive - gm)
    return dict(pick=pick, naive=naive, xbar2=xbar2, s2=s2, se2=se2, B=B, shrink=shrink, Xw=X[ar, pick], n=n)


def report(sr, Fr, m, intervals=False):
    """Fr: (R, >= m) fresh scores of the winner.  Returns {estimator: (R,)} and, if asked, {interval: (lo, hi)}."""
    n = sr["n"]; f = Fr[:, :m]; fresh = f.mean(1); naive = sr["naive"]
    e = {"fresh": fresh, "pooled": (n * naive + m * fresh) / (n + m)}
    if n < 2: return e, {}
    e["shrink_fresh"] = (n * sr["shrink"] + m * fresh) / (n + m)
    vs = sr["B"] * sr["se2"]
    for name, vf in (("ivw", sr["s2"] / m), ("ivw_fv", (f.var(1, ddof=1) if m > 1 else sr["s2"]) / m)):
        tot = vs + vf
        w = np.where(tot > 0, vs / np.where(tot > 0, tot, 1.0), m / (n + m))          # weight on the fresh mean
        e[name] = (1 - w) * sr["shrink"] + w * fresh
    allw = np.concatenate([sr["Xw"], f], 1); sd_all = allw.std(1, ddof=1)
    sig = np.sqrt(sr["s2"])
    e["cu"] = umvcue(naive, sr["xbar2"], fresh, n, m, sig)
    e["cu_own"] = umvcue(naive, sr["xbar2"], fresh, n, m, sd_all)
    iv = {}
    if intervals:
        hf = stats.t.ppf(0.975, m - 1) * f.std(1, ddof=1) / np.sqrt(m)
        hp = stats.t.ppf(0.975, n + m - 1) * sd_all / np.sqrt(n + m)
        # each entry: lower, upper, centre, critical value x per-seed sd (the last two only for the truth-noise adjustment)
        iv["fresh_t"] = (fresh - hf, fresh + hf, fresh, hf * np.sqrt(m)); iv["pooled_t"] = (e["pooled"] - hp, e["pooled"] + hp, e["pooled"], hp * np.sqrt(n + m))
        iv["cu_ci"] = cu_interval(naive, sr["xbar2"], fresh, n, m, sig) + (e["cu"], ZC * sig)
        iv["cu_own_ci"] = cu_interval(naive, sr["xbar2"], fresh, n, m, sd_all) + (e["cu_own"], ZC * sd_all)
    return e, iv


def self_test(rng):
    """The vectorised shrink must equal arl_shrink_v2.shrink; the quadrature must match brute force."""
    X = rng.standard_normal((50, 8, 5)) * rng.uniform(0.2, 3, (50, 8, 1)) + rng.standard_normal((50, 8, 1))
    sr = search(X); worst = 0.0
    for r in range(50):
        pk = int(np.argmax(X[r].mean(1))); est, hw = a2.shrink(X[r], pk, np.arange(8))
        worst = max(worst, abs(est - sr["shrink"][r]), abs(hw - 1.96 * np.sqrt(sr["B"][r] * sr["se2"][r])))
        assert pk == sr["pick"][r]
    say(f"self-test: vectorised shrink vs arl_shrink_v2.shrink, max abs difference over 50 searches {worst:.2e}")
    assert worst < 1e-9
    n, m, mup, zp = 5, 3, -0.7, 0.4
    x = mup + rng.standard_normal(4_000_000); x = x[x > 0]; y = mup + np.sqrt(n / m) * rng.standard_normal(x.size)
    mc = float(((n * x + m * y) / (n + m) <= zp).mean()); qd = float(cond_cdf(zp, mup, n, m))
    say(f"self-test: conditional cdf by quadrature {qd:.4f} vs brute force {mc:.4f} (n=5, m=3, {x.size} draws, MC s.e. {np.sqrt(mc * (1 - mc) / x.size):.4f})")
    assert abs(mc - qd) < 5 * np.sqrt(mc * (1 - mc) / x.size) + 1e-4


# ---------------------------------------------------------------------------------------------- simulation check
def sim_check():
    rng = np.random.default_rng(SEED_SIM); out = {}
    q = lambda k: stats.norm.ppf((np.arange(k) + 0.5) / k)
    scen = []
    for k, n, m in ((4, 5, 3), (8, 3, 15), (8, 5, 3), (8, 5, 15), (64, 3, 3), (64, 3, 15)):
        scen.append((f"equal means, k={k} n={n} m={m}", k, n, m, np.zeros(k), np.ones(k)))
        scen.append((f"spread means (sd 0.5), k={k} n={n} m={m}", k, n, m, 0.5 * q(k), np.ones(k)))
    for m in (3, 15):
        scen.append((f"UNEQUAL variances (sd 0.3..1.7 rising with the mean), spread means, k=8 n=5 m={m}", 8, 5, m, 0.5 * q(8), np.linspace(0.3, 1.7, 8)))
    say("\n== 0. Simulation check on normal data with known truth (seed sd 1 unless stated; %d repetitions per row) ==" % R_SIM)
    say("   bias with Monte Carlo s.e. in brackets; cu_known uses the true sigma of the selected arm, cu the pooled sample")
    say("   variance of the search (as on RL-2), cu_own the winner's own n+m seeds; cu_alt is the inverted-coefficient form.")
    say("   coverage of nominal 95% intervals: ci_known = exact conditional interval with the true sigma.")
    ch = 20000
    for label, k, n, m, mus, sds in scen:
        errs, cov = {}, {}
        for _ in range(R_SIM // ch):
            X = mus[None, :, None] + sds[None, :, None] * rng.standard_normal((ch, k, n)); sr = search(X)
            tr = mus[sr["pick"]]; sg = sds[sr["pick"]]; Fr = tr[:, None] + sg[:, None] * rng.standard_normal((ch, m))
            e, iv = report(sr, Fr, m, intervals=True); e["naive"] = sr["naive"]; e["shrink"] = sr["shrink"]
            e["cu_known"] = umvcue(sr["naive"], sr["xbar2"], e["fresh"], n, m, sg)
            e["cu_alt"] = umvcue(sr["naive"], sr["xbar2"], e["fresh"], n, m, sg, alt=True)
            iv["ci_known"] = cu_interval(sr["naive"], sr["xbar2"], e["fresh"], n, m, sg)
            inside_pt = (iv["ci_known"][0] <= e["cu_known"]) & (e["cu_known"] <= iv["ci_known"][1]); cov.setdefault("point_inside", []).append(inside_pt)
            hz = ZC * sg / np.sqrt(n + m); iv["pooled_z_known"] = (e["pooled"] - hz, e["pooled"] + hz)
            for a, v in e.items(): errs.setdefault(a, []).append(v - tr)
            for a, v in iv.items(): cov.setdefault(a, []).append((v[0] <= tr) & (tr <= v[1]))
        res = {}
        for a, v in errs.items():
            v = np.concatenate(v); res[a] = [float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)), float(np.sqrt(np.mean(v * v)))]
        for a, v in cov.items(): res["cov_" + a] = float(np.concatenate(v).mean())
        out[label] = res
        say(f"  {label}")
        say("     bias: " + " | ".join(f"{a} {res[a][0]:+.4f} ({res[a][1]:.4f})" for a in ("naive", "pooled", "fresh", "cu_known", "cu", "cu_own", "cu_alt", "shrink_fresh", "ivw")))
        say("     RMSE: " + " | ".join(f"{a} {res[a][2]:.4f}" for a in ("naive", "pooled", "fresh", "cu_known", "cu", "cu_own", "shrink_fresh", "ivw"))
            + f"   |bias|/s.e. of cu_known = {abs(res['cu_known'][0]) / res['cu_known'][1]:.2f}")
        say("     coverage: " + " | ".join(f"{a} {res['cov_' + a]:.3f}" for a in ("ci_known", "cu_ci", "cu_own_ci", "pooled_z_known", "pooled_t", "fresh_t")) + f"   (cu_known inside its interval: {res['cov_point_inside']:.4f})")
    zs = [abs(v["cu_known"][0]) / v["cu_known"][1] for lab, v in out.items() if "UNEQUAL" not in lab]
    say(f"   summary, 12 equal-variance scenarios: largest |bias| / s.e. of cu_known = {max(zs):.2f}; of the naive score = "
        f"{max(abs(v['naive'][0]) / v['naive'][1] for lab, v in out.items() if 'UNEQUAL' not in lab):.0f}; "
        f"exact conditional interval coverage {min(v['cov_ci_known'] for v in out.values()):.3f} to {max(v['cov_ci_known'] for v in out.values()):.3f}")
    return out


# ------------------------------------------------------------------------------------------------- RL-2, part A
def batch(v, nb):
    v = np.asarray(v, float).reshape(nb, -1); return np.stack([v.sum(1), (v * v).sum(1)], 1)


def run_main(Y, rng):
    C, S = Y.shape; ar = np.arange(R); acc, cov, misc = {}, {}, {}
    perm = rng.permuted(np.tile(np.arange(S), (R, 1)), axis=1)
    A, F, T = perm[:, :NSEL], perm[:, NSEL:NSEL + NFRESH], perm[:, NSEL + NFRESH:NSEL + NFRESH + NTRUTH]
    truths = {}
    for tag, cols in (("t30", T), ("t25", T[:, :NTRUTH_ALT])):
        M = np.zeros((R, S)); np.put_along_axis(M, cols, 1.0 / cols.shape[1], 1); tm = M @ Y.T
        truths[tag] = (tm, np.percentile(tm, 95, axis=1) - np.median(tm, axis=1) + 1e-12)
    misc["scale30_mean"] = float(truths["t30"][1].mean()); misc["scale25_mean"] = float(truths["t25"][1].mean())
    m50 = Y.mean(1); misc["scale50"] = float(np.percentile(m50, 95) - np.median(m50) + 1e-12)
    for k in KS:
        idx = np.argsort(rng.random((R, C)), axis=1)[:, :k]     # k distinct configurations in uniformly random order
        for n in NS:
            sr = search(Y[idx[:, :, None], A[:, None, :n]]); cp = idx[ar, sr["pick"]]; Fr = Y[cp[:, None], F]
            tr = {t: (truths[t][0][ar, cp], truths[t][1]) for t in truths}
            noise = Y[cp[:, None], T].var(1, ddof=1) / NTRUTH / tr["t30"][1] ** 2       # truth-noise part of the squared error
            acc[(k, n, 0, "B0")] = batch(sr["B"] <= 0, NB)                                    # searches whose between-configuration variance estimate is zero
            acc[(k, n, 0, "truthnoise")] = batch(np.sqrt(noise), NB)                         # column 1 = sum of the noise variance

            def put(m, name, v):
                acc[(k, n, m, name)] = batch((v - tr["t30"][0]) / tr["t30"][1], NB)
                acc[(k, n, m, name, "t25")] = batch((v - tr["t25"][0]) / tr["t25"][1], NB)
            put(0, "naive", sr["naive"]); put(0, "shrink", sr["shrink"])
            for m in MALL:
                e, iv = report(sr, Fr, m, intervals=m in MS)
                for name, v in e.items():
                    if name in ("fresh", "pooled") or m in MS: put(m, name, v)
                for name, (lo, hi, ctr, qs) in iv.items():
                    for t in ("t30", "t25") if name in ("fresh_t", "pooled_t") else ("t30",):
                        trv, sc = tr[t]; hw = (hi - lo) / 2 / sc; inside = (lo - TOL * sc <= trv) & (trv <= hi + TOL * sc)
                        # the truth is a mean of nt seeds: add its sampling error to each side in quadrature (a prediction interval for it)
                        nt = NTRUTH if t == "t30" else NTRUTH_ALT; ex = qs ** 2 / nt
                        lo2 = ctr - np.sqrt(np.maximum(ctr - lo, 0) ** 2 + ex); hi2 = ctr + np.sqrt(np.maximum(hi - ctr, 0) ** 2 + ex)
                        inside2 = (lo2 - TOL * sc <= trv) & (trv <= hi2 + TOL * sc)
                        cov[(k, n, m, name) + (() if t == "t30" else ("t25",))] = dict(
                            cover=batch(inside, NB)[:, 0] / (R // NB), cover_adj=batch(inside2, NB)[:, 0] / (R // NB), hw_mean=float(hw.mean()), hw_median=float(np.median(hw)),
                            hw_p90=float(np.percentile(hw, 90)), zero_width=float((hw < 1e-12).mean()),
                            truth_below=float((trv < lo - TOL * sc).mean()), truth_above=float((trv > hi + TOL * sc).mean()))
    return acc, cov, misc


# ------------------------------------------------------------------------------------------------- RL-2, part B
def ec_allocations():
    out = []
    for k in EC_KS:
        for tot in EC_TOTALS:
            for n in range(1, 50):
                m = tot - k * n
                if m >= 1 and n + m <= 50 - EC_TRUTH: out.append((k, tot, n, m))
    return out


def run_ec(Y, rng):
    C, S = Y.shape; ar = np.arange(R_EC); acc = {}
    perm = rng.permuted(np.tile(np.arange(S), (R_EC, 1)), axis=1); T = perm[:, S - EC_TRUTH:]
    M = np.zeros((R_EC, S)); np.put_along_axis(M, T, 1.0 / EC_TRUTH, 1); tm = M @ Y.T
    m50 = Y.mean(1); med = np.median(m50); sc = np.percentile(m50, 95) - med + 1e-12
    idxs = {k: np.argsort(rng.random((R_EC, C)), axis=1)[:, :k] for k in EC_KS}
    for k, tot, n, m in ec_allocations():
        idx = idxs[k]; sr = search(Y[idx[:, :, None], perm[:, None, :n]]); cp = idx[ar, sr["pick"]]
        Fr = Y[cp[:, None], perm[:, n:n + m]]; trv = tm[ar, cp]; e, _ = report(sr, Fr, m); e["naive"] = sr["naive"]
        if n >= 2: e["shrink"] = sr["shrink"]
        for name, v in e.items(): acc[(k, tot, n, m, name)] = batch((v - trv) / sc, NB_EC)
        noise = Y[cp[:, None], T].var(1, ddof=1) / EC_TRUTH / sc ** 2
        acc[(k, tot, n, m, "noise2")] = batch(np.sqrt(noise), NB_EC)                   # column 1 of the batch = sum of the noise variance
        rank = ((tm < trv[:, None]).sum(1) + 0.5 * ((tm == trv[:, None]).sum(1) - 1)) / (C - 1)
        acc[(k, tot, n, m, "rank")] = batch(rank, NB_EC); acc[(k, tot, n, m, "quality")] = batch((trv - med) / sc, NB_EC)
    return acc


# ------------------------------------------------------------------------------------------------- aggregation
class Agg:
    """Per-landscape batch sums -> medians over landscapes, Monte Carlo errors from batches, environment bootstrap."""

    def __init__(self, acc, names, reps, nb):
        self.acc, self.names, self.reps, self.nb, self.per = acc, names, reps, nb, reps // nb
        self.env = np.array([x.split("_", 1)[1] for x in names]); self.envs = sorted(set(self.env))
        brng = np.random.default_rng(SEED_BOOT)
        boot = [np.concatenate([np.where(self.env == self.envs[i])[0] for i in brng.choice(len(self.envs), len(self.envs))]) for _ in range(2000)]
        self.bootmat = np.full((2000, max(map(len, boot))), len(names))       # padded with an index that points at a nan
        for j, b in enumerate(boot): self.bootmat[j, :len(b)] = b

    def S(self, key): return np.stack([self.acc[l][key] for l in self.names])            # (L, nb, 2)

    def bias(self, key): s = self.S(key)[:, :, 0]; return s.sum(1) / self.reps, s / self.per

    def mse(self, key): s = self.S(key)[:, :, 1]; return s.sum(1) / self.reps, s / self.per

    def rmse(self, key): f, b = self.mse(key); return np.sqrt(f), np.sqrt(b)

    def med(self, full, bat):
        """median over landscapes, its Monte Carlo s.e., and the s.d. of the same statistic in one batch"""
        mb = np.median(bat, axis=0); sd = float(mb.std(ddof=1)); return float(np.median(full)), sd / np.sqrt(self.nb), sd

    def envci(self, v):
        """95% interval of the median over landscapes, resampling environments (a landscape goes with its environment)"""
        b = np.nanmedian(np.append(np.asarray(v, float), np.nan)[self.bootmat], axis=1)
        return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    def vmean(self, key, ref):
        """difference of per-landscape means (key minus ref): landscapes where key is higher, median difference, s.e., environment interval"""
        (fa, ba), (fb, bb) = self.bias(key), self.bias(ref); d = fa - fb; lo, hi = self.envci(d); m_, se, _ = self.med(d, ba - bb)
        return dict(higher=int((d > 0).sum()), med_diff=m_, se=se, lo=lo, hi=hi)

    def net(self, alloc, name):
        """per-landscape RMSE net of truth noise for an equal-cost allocation (full sample, batches)"""
        nz = self.S(alloc + ("noise2",))[:, :, 1]; mf, mb = self.mse(alloc + (name,))
        return np.sqrt(np.maximum(mf - nz.sum(1) / self.reps, 0)), np.sqrt(np.maximum(mb - nz / self.per, 0))

    def vnet(self, a, b, name="pooled"):
        (fa, ba), (fb, bb) = self.net(a, name), self.net(b, name); d = fa - fb; lo, hi = self.envci(d); m_, se, _ = self.med(d, ba - bb)
        return dict(lower=int((d < 0).sum()), med_diff=m_, se=se, lo=lo, hi=hi)

    def versus(self, key, ref):
        """RMSE of key against RMSE of ref: landscapes won, clearly won / clearly lost (paired batches, |t| > 2.09),
        median difference with Monte Carlo s.e. and environment-bootstrap interval"""
        (fa, ba), (fb, bb) = self.rmse(key), self.rmse(ref); d = fa - fb
        (ma, mba), (mb_, mbb) = self.mse(key), self.mse(ref); db = mba - mbb
        t = db.mean(1) / (db.std(1, ddof=1) / np.sqrt(self.nb) + 1e-300)
        lo, hi = self.envci(d); m_, se, _ = self.med(d, ba - bb)
        return dict(wins=int((d < 0).sum()), clear_wins=int((t < -2.093).sum()), clear_losses=int((t > 2.093).sum()),
                    med_diff=m_, se=se, lo=lo, hi=hi)


def fmt_br(b, r): return f"{b:+.3f}/{r:.3f}"


def main():
    say("rev5_fresh_seeds.py  " + time.strftime("%Y-%m-%d %H:%M:%S"))
    say(f"part A: R={R} repetitions per landscape in {NB} batches; split {NSEL} selection + {NFRESH} fresh + {NTRUTH} truth "
        f"(alternative truth: first {NTRUTH_ALT} of the {NTRUTH}); k in {KS}, n in {NS}, m in {MS} (fresh and pooled for every m in 1..15)")
    say(f"part B: R={R_EC}; selection = first n, fresh = next m, truth = last {EC_TRUTH}; seeds {SEED_MAIN}/{SEED_SIM}/{SEED_EC}, environment bootstrap seed {SEED_BOOT} (2000 resamples)")
    self_test(np.random.default_rng(1))
    for n in NS:
        for m in MS:
            tab = ci_table(n, m)
            say(f"conditional-interval table n={n} m={m}: left slope {tab['slL']:.4f}/{tab['slU']:.4f} (asymptote (n+m)/m = {(n + m) / m:.4f}), gap to the unconditional limits at z'=25: {tab['endgap']:.1e}")
    out = {"meta": dict(R=R, NB=NB, R_EC=R_EC, R_SIM=R_SIM, split=[NSEL, NFRESH, NTRUTH], truth_alt=NTRUTH_ALT, ec_truth=EC_TRUTH,
                        seeds=[SEED_MAIN, SEED_SIM, SEED_EC, SEED_BOOT], KS=KS, NS=NS, MS=MS)}
    t = time.time(); out["simulation"] = sim_check(); say(f"   [simulation: {time.time() - t:.0f} s]")

    files = __import__("rl2_files").rl2_files(); rngA = np.random.default_rng(SEED_MAIN); rngB = np.random.default_rng(SEED_EC)
    accA, covA, miscA, accB = {}, {}, {}, {}
    t = time.time()
    for f in files:
        Y = a2.load_rl2(f)
        if np.ptp(Y.mean(1)) < 1e-9: continue
        name = os.path.basename(f)[:-4]; accA[name], covA[name], miscA[name] = run_main(Y, rngA); miscA[name]["shape"] = list(Y.shape)
        accB[name] = run_ec(Y, rngB)
    names = list(accA); A = Agg(accA, names, R, NB); L = len(names)
    say(f"\nRL-2: {L} landscapes, {len(A.envs)} environments ({', '.join(A.envs)}); configurations {min(miscA[l]['shape'][0] for l in names)}-{max(miscA[l]['shape'][0] for l in names)} x {miscA[names[0]]['shape'][1]} seeds   [RL-2 parts A+B: {time.time() - t:.0f} s]")
    res = {"landscapes": names, "environments": A.envs, "cells": {}, "coverage": {}, "per_landscape": {}}

    # ---- 1. main table
    say("\n== 1. Bias / RMSE, median over 19 landscapes (truth = 30 held-out seeds).  In brackets: landscapes with RMSE below the")
    say("      naive score's / below pooling's.  Monte Carlo s.e. of the medians: see the line under each block. ==")
    for k in KS:
        for n in NS:
            nv = (k, n, 0, "naive"); line = []
            for name in ("naive", "shrink"):
                key = (k, n, 0, name); b, sb, _ = A.med(*A.bias(key)); r, sr_, _ = A.med(*A.rmse(key)); bf = A.bias(key)[0]
                res["cells"]["|".join(map(str, key))] = dict(bias=b, bias_se=sb, rmse=r, rmse_se=sr_, bias_min=float(bf.min()), bias_max=float(bf.max()),
                                                             rmse_ci=A.envci(A.rmse(key)[0]), bias_ci=A.envci(bf),
                                                             vs_naive=A.versus(key, nv) if name != "naive" else None)
                line.append(f"{name} {fmt_br(b, r)}" + ("" if name == "naive" else f" ({A.versus(key, nv)['wins']})"))
            say(f"  best of {k:2d} on {n} seeds: " + " | ".join(line) + f"      [root-mean-square truth noise, 30 seeds: {A.med(*A.rmse((k, n, 0, 'truthnoise')))[0]:.3f}; share of searches with zero estimated between-configuration variance (shrink = grand mean): median {A.med(*A.bias((k, n, 0, 'B0')))[0]:.3f}, max {A.bias((k, n, 0, 'B0'))[0].max():.3f}]")
            semax = 0.0
            for m in MS:
                line = []
                for name in ("fresh", "pooled") + FULL:
                    key = (k, n, m, name); b, sb, _ = A.med(*A.bias(key)); r, sr_, _ = A.med(*A.rmse(key)); bf = A.bias(key)[0]
                    vn = A.versus(key, nv); vp = A.versus(key, (k, n, m, "pooled")) if name != "pooled" else None
                    nb_abs = int((np.abs(bf) < np.abs(A.bias(nv)[0])).sum())
                    res["cells"]["|".join(map(str, key))] = dict(bias=b, bias_se=sb, rmse=r, rmse_se=sr_, bias_min=float(bf.min()), bias_max=float(bf.max()),
                                                                 rmse_ci=A.envci(A.rmse(key)[0]), bias_ci=A.envci(bf), vs_naive=vn, vs_pooled=vp, absbias_below_naive=nb_abs)
                    semax = max(semax, sb, sr_)
                    line.append(f"{name} {fmt_br(b, r)} ({vn['wins']}" + (f"/{vp['wins']})" if vp else ")"))
                say(f"      m={m:2d}: " + " | ".join(line))
            say(f"      (largest Monte Carlo s.e. of any median in this block: {semax:.4f})")

    # ---- 2. crossover
    say("\n== 2. Crossover: RMSE of fresh-only and of pooling against the naive score, m = 1..15 (median over landscapes; wins of 19) ==")
    res["crossover"] = {}
    for k in KS:
        for n in NS:
            nv = (k, n, 0, "naive"); rn = A.med(*A.rmse(nv))[0]; row, rowp = [], []; first_med = first_maj = first_ci = first_pool = None
            for m in MALL:
                v = A.versus((k, n, m, "fresh"), nv); r = A.med(*A.rmse((k, n, m, "fresh")))[0]
                vp = A.versus((k, n, m, "fresh"), (k, n, m, "pooled"))
                row.append(f"{m}:{r:.2f}({v['wins']})"); rowp.append(f"{m}:{vp['med_diff']:+.3f}({vp['wins']})")
                if first_med is None and r < rn: first_med = m
                if first_maj is None and v["wins"] >= 10: first_maj = m
                if first_ci is None and v["hi"] < 0: first_ci = m
                if first_pool is None and vp["med_diff"] < 0: first_pool = m
                res["crossover"][f"{k}|{n}|{m}"] = dict(fresh_rmse=r, naive_rmse=rn, vs_naive=v, vs_pooled=vp)
            res["crossover"][f"{k}|{n}|first"] = dict(median_rmse_below_naive=first_med, majority_of_landscapes=first_maj, env_interval_excludes_zero=first_ci, median_below_pooled=first_pool)
            say(f"  best of {k:2d} on {n} seeds: naive {rn:.3f}. fresh-only m:RMSE(wins vs naive): " + " ".join(row))
            say(f"        first m with median RMSE below naive: {first_med}; with a majority of landscapes (>=10): {first_maj}; with the environment-bootstrap interval of the median difference below zero: {first_ci}")
            say(f"        fresh minus pooled, median RMSE difference (landscapes where fresh beats pooled): " + " ".join(rowp) + f"   first m with fresh below pooled: {first_pool}")

    # ---- 3. contrasts
    say("\n== 3. Paired contrasts of RMSE: median over landscapes of the difference [environment-bootstrap 95% interval] (Monte Carlo s.e.); wins / clear wins / clear losses of 19 ==")
    res["contrasts"] = {}
    pairs = (("fresh", "naive"), ("pooled", "naive"), ("cu", "naive"), ("fresh", "pooled"), ("shrink_fresh", "pooled"), ("ivw", "pooled"), ("ivw_fv", "pooled"),
             ("cu", "pooled"), ("cu_own", "pooled"), ("cu", "fresh"), ("cu", "shrink_fresh"), ("cu_own", "cu"), ("ivw", "shrink_fresh"))
    for k in KS:
        for n in NS:
            for m in MS:
                line = []
                for a, b in pairs:
                    v = A.versus((k, n, m, a), (k, n, 0, "naive") if b == "naive" else (k, n, m, b)); res["contrasts"][f"{k}|{n}|{m}|{a}-{b}"] = v
                    line.append(f"{a}-{b} {v['med_diff']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}] ({v['se']:.3f}) {v['wins']}/{v['clear_wins']}/{v['clear_losses']}")
                say(f"  k={k:2d} n={n} m={m:2d}: " + " | ".join(line))

    # ---- bias detail
    say("\n== 3b. Bias: median over landscapes [environment-bootstrap interval] (Monte Carlo s.e.), range over landscapes, landscapes with |bias| below the naive score's ==")
    for k in KS:
        for n in NS:
            c = res["cells"][f"{k}|{n}|0|naive"]; say(f"  best of {k:2d} on {n} seeds: naive {c['bias']:+.3f} [{c['bias_ci'][0]:+.3f},{c['bias_ci'][1]:+.3f}] ({c['bias_se']:.3f}) range {c['bias_min']:+.2f}..{c['bias_max']:+.2f}")
            for m in MS:
                line = []
                for name in ("fresh", "pooled", "shrink_fresh", "ivw", "cu", "cu_own"):
                    c = res["cells"][f"{k}|{n}|{m}|{name}"]
                    line.append(f"{name} {c['bias']:+.3f} [{c['bias_ci'][0]:+.3f},{c['bias_ci'][1]:+.3f}] ({c['bias_se']:.3f}) {c['bias_min']:+.2f}..{c['bias_max']:+.2f} n={c['absbias_below_naive']}")
                say(f"      m={m:2d}: " + " | ".join(line))

    # ---- 4. coverage
    say("\n== 4. Coverage of nominal 95% intervals.  'raw' = the interval as a user would compute it, scored against the 30-seed truth mean (the original protocol).")
    say("      'adj' = the same interval with the truth's own sampling error added in quadrature (critical value x sd / sqrt(30) on each side), i.e. a 95% prediction interval")
    say("      for the 30-seed mean; adj is the calibration check, because the truth is itself a noisy mean.  An exact t-interval on N normal seeds would cover a 30-seed truth")
    say("      mean with probability: " + ", ".join(f"N={N}: {2 * stats.t.cdf(stats.t.ppf(0.975, N - 1) / np.sqrt(1 + N / NTRUTH), N - 1) - 1:.3f}" for N in (3, 5, 6, 8, 10, 13, 15, 18, 20)) + "  (raw benchmark; 0.950 for adj).")
    say("      Each entry: raw / adj coverage, median over landscapes [min..max of adj over landscapes] (Monte Carlo s.e. of the adj median); hw = half-width, median over landscapes of the per-landscape MEDIAN / MEAN ==")
    for k in KS:
        for n in NS:
            for m in MS:
                line = []
                for name in ("fresh_t", "pooled_t", "cu_ci", "cu_own_ci"):
                    raw = np.stack([covA[l][(k, n, m, name)]["cover"] for l in names]).mean(1)
                    cb = np.stack([covA[l][(k, n, m, name)]["cover_adj"] for l in names]); full = cb.mean(1); mb = np.median(cb, 0)
                    g = lambda fld: float(np.median([covA[l][(k, n, m, name)][fld] for l in names]))
                    d = dict(coverage_raw=float(np.median(raw)), raw_min=float(raw.min()), raw_max=float(raw.max()), raw_env_ci=A.envci(raw), per_landscape_raw={l: float(x) for l, x in zip(names, raw)},
                             coverage=float(np.median(full)), se=float(mb.std(ddof=1) / np.sqrt(NB)), min=float(full.min()), max=float(full.max()), env_ci=A.envci(full),
                             hw_median=g("hw_median"), hw_mean=g("hw_mean"), hw_p90=g("hw_p90"), zero_width=g("zero_width"), truth_below=g("truth_below"), truth_above=g("truth_above"),
                             per_landscape={l: float(x) for l, x in zip(names, full)})
                    res["coverage"][f"{k}|{n}|{m}|{name}"] = d
                    line.append(f"{name} {d['coverage_raw']:.3f} / {d['coverage']:.3f} [{d['min']:.2f}..{d['max']:.2f}] ({d['se']:.3f}) hw {d['hw_median']:.2f}/{d['hw_mean']:.2f} miss lo/hi {d['truth_below']:.3f}/{d['truth_above']:.3f}")
                say(f"  k={k:2d} n={n} m={m:2d}: " + " | ".join(line))
    say("   (miss lo/hi = share of repetitions with the truth below the lower / above the upper limit of the raw interval, median over landscapes; zero-width share, median over landscapes, at k=8 n=5 m=3: "
        + ", ".join(f"{nm} {res['coverage'][f'8|5|3|{nm}']['zero_width']:.3f}" for nm in ("fresh_t", "pooled_t", "cu_ci")) + ")")

    say("   per landscape, adj coverage of fresh_t / pooled_t / cu_ci / cu_own_ci:")
    for (k, n, m) in ((8, 5, 5), (8, 5, 15), (64, 3, 15)):
        say(f"     best of {k} on {n}, m={m}: " + "; ".join(f"{l} " + "/".join(f"{res['coverage'][f'{k}|{n}|{m}|{nm}']['per_landscape'][l]:.2f}" for nm in ("fresh_t", "pooled_t", "cu_ci", "cu_own_ci")) for l in names))

    # ---- 5. per landscape
    say("\n== 5. Per landscape, bias/RMSE (truth 30).  Cells: best of 8 on 5 seeds with m = 5 and 15; best of 64 on 3 seeds with m = 3 and 15 ==")
    for (k, n, m) in ((8, 5, 5), (8, 5, 15), (64, 3, 3), (64, 3, 15)):
        say(f"  -- best of {k} on {n} seeds, m = {m}")
        cols = [(k, n, 0, "naive")] + [(k, n, m, e) for e in ("fresh", "pooled", "shrink_fresh", "ivw", "cu", "cu_own")]
        for i, l in enumerate(names):
            say(f"     {l[:32]:32s} " + " | ".join(f"{key[3]} {fmt_br(A.bias(key)[0][i], A.rmse(key)[0][i])}" for key in cols))
    for l_i, l in enumerate(names):
        res["per_landscape"][l] = {"|".join(map(str, key)): [float(A.bias(key)[0][l_i]), float(A.rmse(key)[0][l_i]),
                                                              float(A.bias(key)[1][l_i].std(ddof=1) / np.sqrt(NB)), float(A.rmse(key)[1][l_i].std(ddof=1) / np.sqrt(NB))]
                                   for key in accA[l] if len(key) == 4 and key[3] not in ("truthnoise", "B0")}
        res["per_landscape"][l].update(miscA[l])
    say("\n== 5b. Failures: per estimator, cells (of 32) in which its RMSE exceeds pooling's by more than 25%, and in which |bias| exceeds 0.15, by landscape (only landscapes with any) ==")
    res["failures"] = {}
    for name in ("fresh",) + FULL:
        rows = []
        for i, l in enumerate(names):
            bad_r, bad_b, worst, worstb = 0, 0, (0, None), (0, None)
            for k in KS:
                for n in NS:
                    for m in MS:
                        r = A.rmse((k, n, m, name))[0][i] / A.rmse((k, n, m, "pooled"))[0][i]; b = A.bias((k, n, m, name))[0][i]
                        bad_r += r > 1.25; bad_b += abs(b) > 0.15
                        if r > worst[0]: worst = (float(r), f"k={k} n={n} m={m}")
                        if abs(b) > abs(worstb[0]): worstb = (float(b), f"k={k} n={n} m={m}")
            if bad_r or bad_b: rows.append((l, int(bad_r), int(bad_b), worst, worstb))
        res["failures"][name] = rows
        say(f"  {name}: " + ("none" if not rows else ""))
        for l, br, bb, w, wb in rows:
            say(f"     {l[:32]:32s} RMSE > 1.25 x pooled in {br:2d} cells (worst ratio {w[0]:.2f} at {w[1]}); |bias| > 0.15 in {bb:2d} cells (largest {wb[0]:+.2f} at {wb[1]})")

    # ---- 6. truth 30 vs 25, and the original numbers
    say("\n== 6a. Truth from 30 seeds against truth from 25 (same repetitions; scale recomputed from each truth) ==")
    dr, db_ = [], []
    for key in [kk for kk in accA[names[0]] if len(kk) == 4 and kk[3] not in ("truthnoise", "B0")]:
        dr.append(A.med(*A.rmse(key + ("t25",)))[0] - A.med(*A.rmse(key))[0]); db_.append(A.med(*A.bias(key + ("t25",)))[0] - A.med(*A.bias(key))[0])
    res["truth30_vs_25"] = dict(n_cells=len(dr), rmse_diff_mean=float(np.mean(dr)), rmse_diff_min=float(np.min(dr)), rmse_diff_max=float(np.max(dr)), bias_diff_min=float(np.min(db_)), bias_diff_max=float(np.max(db_)))
    say(f"  over {len(dr)} (cell, estimator) medians: RMSE(truth 25) - RMSE(truth 30) mean {np.mean(dr):+.4f}, range {np.min(dr):+.4f} to {np.max(dr):+.4f}; bias difference range {np.min(db_):+.4f} to {np.max(db_):+.4f}")
    say("  mean scale ratio (truth-30 split scale / 50-seed scale), median over landscapes: %.3f; (truth-25 / truth-30): %.3f"
        % (np.median([miscA[l]["scale30_mean"] / miscA[l]["scale50"] for l in names]), np.median([miscA[l]["scale25_mean"] / miscA[l]["scale30_mean"] for l in names])))
    say("\n== 6b. Draft baselines against this run (truth 25, m = 3).  draft = medians recomputed from the saved json of each script; z = (draft - here) / sqrt(sd of a 1,000-repetition median^2 + s.e. here^2) ==")
    drafts = {"arl_shrink_v2": json.load(open("pilots/out/arl_shrink_v2.json"))["rl2"], "arl_comparators": json.load(open("pilots/out/arl_comparators.json"))}
    res["draft_check"] = []; mapping = (("naive", 0, "naive"), ("shrink", 0, "shrink"), ("fresh3", 3, "fresh"), ("pooled", 3, "pooled"), ("shrink_fresh", 3, "shrink_fresh"))
    nflag = ntot = 0
    for src, d in drafts.items():
        for k in KS:
            for n in NS:
                line = []
                for dn, m, mine in mapping:
                    key = (k, n, m, mine, "t25")
                    for j, (fn, lab) in enumerate(((A.bias, "bias"), (A.rmse, "rmse"))):
                        here, se, sd1 = A.med(*fn(key)); dv = float(np.median([d[l][f"{k}|{n}|{dn}"][j] for l in names])); z = (dv - here) / np.sqrt(sd1 ** 2 + se ** 2)
                        ntot += 1; nflag += abs(z) > 2
                        res["draft_check"].append(dict(source=src, k=k, n=n, est=dn, stat=lab, draft=dv, here=here, sd_1000=sd1, z=float(z)))
                        line.append(f"{dn} {lab} {dv:+.3f} vs {here:+.3f} z={z:+.1f}" + (" <<" if abs(z) > 2 else ""))
                say(f"  {src:15s} k={k:2d} n={n}: " + " | ".join(line))
    say(f"  {nflag} of {ntot} comparisons have |z| > 2 (about {0.0455 * ntot:.0f} expected by chance if nothing differs)")
    say("  win counts at m = 3 against naive (this run, truth 25 / draft arl_shrink_v2 / draft arl_comparators):")
    for k in KS:
        for n in NS:
            line = []
            for dn, m, mine in mapping[2:]:
                w = A.versus((k, n, m, mine, "t25"), (k, n, 0, "naive", "t25"))["wins"]
                wd = [sum(d[l][f"{k}|{n}|{dn}"][1] < d[l][f"{k}|{n}|naive"][1] for l in names) for d in drafts.values()]
                line.append(f"{dn} {w} / {wd[0]} / {wd[1]}")
            say(f"     k={k:2d} n={n}: " + " | ".join(line))
    say("  interval coverage and mean half-width at m = 3, truth 25 (this run / draft arl_comparators):")
    for k in KS:
        for n in NS:
            line = []
            for nm, dnm, dhw in (("pooled_t", "pooled_t", "hw_pooled"), ("fresh_t", "fresh3_t", "hw_fresh3")):
                cb = np.stack([covA[l][(k, n, 3, nm, "t25")]["cover"] for l in names]).mean(1)
                hw = np.median([covA[l][(k, n, 3, nm, "t25")]["hw_mean"] for l in names]); dc = drafts["arl_comparators"]
                line.append(f"{nm} {np.median(cb):.3f} / {np.median([dc[l][f'cov|{k}|{n}|{dnm}'] for l in names]):.3f}, half-width {hw:.2f} / {np.median([dc[l][f'{k}|{n}|{dhw}'][0] for l in names]):.2f}")
            say(f"     k={k:2d} n={n}: " + " | ".join(line))

    # ---- 7. equal cost
    B = Agg(accB, names, R_EC, NB_EC); res["equal_cost"] = {}
    say(f"\n== 7. Equal cost: total runs = k n + m.  Truth = {EC_TRUTH} seeds; unit = landscape (95th pct - median) of 50-seed means.  Median over landscapes.")
    say("      RMSE is net of truth noise (mean of s^2/14 of the winner's truth seeds subtracted from the squared error); raw RMSE in square brackets for pooled.")
    say("      rank = mean percentile rank of the selected configuration's truth; quality = (its truth - median configuration) / (95th pct - median), 1 = the 95th-percentile configuration. ==")
    for k in EC_KS:
        for tot in EC_TOTALS:
            allocs = [(n, m) for kk, tt, n, m in ec_allocations() if kk == k and tt == tot]
            if not allocs: continue
            say(f"  k={k}, total {tot} runs:")
            best = {}
            for n, m in allocs:
                nz = B.S((k, tot, n, m, "noise2"))[:, :, 1]; nzf = nz.sum(1) / R_EC; nzb = nz / (R_EC // NB_EC)
                line = []; d = {}
                for name in ("naive", "fresh", "pooled", "shrink_fresh", "ivw", "cu"):
                    key = (k, tot, n, m, name)
                    if key not in accB[names[0]]: continue
                    mf, mb = B.mse(key); cf = np.sqrt(np.maximum(mf - nzf, 0)); cb = np.sqrt(np.maximum(mb - nzb, 0))
                    r, se, _ = B.med(cf, cb); b, sb, _ = B.med(*B.bias(key)); raw = B.med(*B.rmse(key))[0]
                    d[name] = dict(bias=b, bias_se=sb, rmse_net=r, rmse_net_se=se, rmse_raw=raw, rmse_net_ci=B.envci(cf), per_landscape_rmse_net=[float(x) for x in cf])
                    line.append(f"{name} {b:+.3f}/{r:.3f}" + (f"[{raw:.3f}]" if name == "pooled" else "") + f"({se:.3f})")
                    if name not in best or r < best[name][0]: best[name] = (r, n, m)
                rk, rse, _ = B.med(*B.bias((k, tot, n, m, "rank"))); rkf = B.bias((k, tot, n, m, "rank"))[0]
                ql, qse, _ = B.med(*B.bias((k, tot, n, m, "quality")))
                d["rank"] = dict(median=rk, se=rse, mean_over_landscapes=float(rkf.mean()), env_ci=B.envci(rkf), per_landscape=[float(x) for x in rkf])
                d["quality"] = dict(median=ql, se=qse, env_ci=B.envci(B.bias((k, tot, n, m, "quality"))[0]), per_landscape=[float(x) for x in B.bias((k, tot, n, m, "quality"))[0]])
                res["equal_cost"][f"{k}|{tot}|{n}|{m}"] = d
                say(f"     n={n:2d} m={m:2d}: " + " | ".join(line) + f" || rank {rk:.3f} ({rse:.3f}) quality {ql:.3f} ({qse:.3f})")
            say("     most accurate allocation per estimator (net RMSE, n, m): " + "; ".join(f"{nm} {v[0]:.3f} at n={v[1]} m={v[2]}" for nm, v in best.items()))
            if len(allocs) > 1:   # paired: pooled at each allocation against pooled at the allocation with most selection seeds
                nref, mref = max(allocs); line = []
                for n, m in allocs:
                    if (n, m) == (nref, mref): continue
                    v = B.versus((k, tot, n, m, "pooled"), (k, tot, nref, mref, "pooled")); res["equal_cost"][f"{k}|{tot}|{n}|{m}"]["pooled_vs_most_selection"] = v
                    line.append(f"n={n},m={m}: {v['med_diff']:+.3f} [{v['lo']:+.3f},{v['hi']:+.3f}] {v['wins']}/19")
                say(f"     pooled raw-RMSE difference against n={nref}, m={mref} (median [environment interval], landscapes better): " + " | ".join(line))
    try:
        say("\n== 7b. Paired contrasts at equal cost against the allocation k=8 with the most selection seeds, same total.  Each entry is (allocation minus reference),")
        say("      median over landscapes [environment-bootstrap interval] (Monte Carlo s.e.), landscapes of 19 in which the allocation is better (higher quality / rank, lower error) ==")
        for tot in EC_TOTALS:
            nref, mref = max((n, m) for kk, tt, n, m in ec_allocations() if kk == 8 and tt == tot); ref = (8, tot, nref, mref)
            say(f"  total {tot} runs, reference k=8 n={nref} m={mref}:")
            for kk, tt, n, m in ec_allocations():
                if tt != tot or (kk, n, m) == (8, nref, mref): continue
                a = (kk, tot, n, m); q = B.vmean(a + ("quality",), ref + ("quality",)); rk = B.vmean(a + ("rank",), ref + ("rank",)); pr = B.vnet(a, ref)
                res["equal_cost"][f"{kk}|{tot}|{n}|{m}"]["vs_k8_reference"] = dict(quality=q, rank=rk, pooled_net_rmse=pr)
                say(f"     k={kk:2d} n={n:2d} m={m:2d}: quality {q['med_diff']:+.3f} [{q['lo']:+.3f},{q['hi']:+.3f}] ({q['se']:.3f}) {q['higher']}/19 | rank {rk['med_diff']:+.3f} [{rk['lo']:+.3f},{rk['hi']:+.3f}] ({rk['se']:.3f}) {rk['higher']}/19"
                    f" | pooled net RMSE {pr['med_diff']:+.3f} [{pr['lo']:+.3f},{pr['hi']:+.3f}] ({pr['se']:.3f}) {pr['lower']}/19")
    except Exception:
        say("section 7b failed:\n" + traceback.format_exc())
    out["rl2"] = res; out["meta"]["seconds"] = time.time() - T0
    say(f"\ntotal {time.time() - T0:.0f} s")
    json.dump(out, open(OUT + ".json", "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o))
    open(OUT + ".log", "w").write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
