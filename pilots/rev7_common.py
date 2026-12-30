"""Shared helpers for the rev7_*.py analyses. Imports rev6_common unchanged.

Conventions (those of rev6_common, kept so that rev7 numbers are comparable with Tables 2 to 5 of an early draft of the paper)
  landscape   C x S array of final returns after the floor rule (missing / non-finite values and values below
              Q1 - 3 IQR are set to Q1 - 3 IQR).
  search      best of k configurations by the mean of n selection seeds, all configurations on the same seed indices.
  TIES        uniformly at random with a seeded generator, scores rounded to 1e-9 of the landscape's range
              (rev6_common.tie_order).
  draw of k   integrated out exactly (rev6_common.rank_weights).
  seeds       selection seeds and truth seeds are always disjoint. MEASURED inflation uses an identity that
              removes truth noise: with shared seed indices, averaging over (selection
              subset of a half A, truth = the other half B) equals averaging over selection subsets of all seeds with
              truth = ALL remaining seeds. `measure` implements the right-hand side.
              Model inputs (the formula's variance components, the top-quarter variance ratio) are taken from a half
              A of the seeds; where a three-way disjoint design is wanted the measurement is made entirely inside the
              other half B (`measure` on Y[:, B]).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import itertools, math, sys
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True
if "pilots" not in sys.path: sys.path.insert(0, "pilots")
import rev6_common as c6

TIE_REL = c6.TIE_REL
_EK = {}


def ek(k):
    if k not in _EK: _EK[k] = c6.emax(k)
    return _EK[k]


# ------------------------------------------------------------------------------------------------ loaders
def floor_rule(Y):
    """the original floor rule on an array of any shape: non-finite -> Q1 - 3 IQR of the finite values; clip below."""
    v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(Y), Y, fl), fl)


def load_rl3(variant="main"):
    """[(name, environment, C x S final returns)] from the cache written by rev7_rl3_cache.py (hporl_v4.load_env,
    unchanged). variant: 'main' (missing seed files drop the configuration; failed runs at the floor Q1 - 3 IQR taken
    over all ten checkpoints, the rule of hporl_v3.analyse), 'floor_min' (failed runs at the lowest finite value, then
    the same floor rule), 'missing_failed' (missing seed files count as failed runs)."""
    f = np.load("pilots/out/rev7_rl3_cache_%s.npz" % ("missing_failed" if variant == "missing_failed" else "main")); out = []
    keep = set(np.load("pilots/out/rev7_rl3_cache_main.npz").files)      # the 38 landscapes of the main variant, in every variant (as Appendix L)
    for key in sorted(f.files):
        if key not in keep: continue
        Y = f[key]
        if variant == "floor_min": Y = np.where(np.isfinite(Y), Y, np.nanmin(Y))
        alg, env = key.split("|"); out.append((f"{alg}_{env}", env, floor_rule(Y)[:, :, -1]))
    return out


def load(coll):
    if coll in ("RL-1", "RL-2"): return c6.load(coll)
    if coll.startswith("RL-3"): return load_rl3(coll.split(":")[1] if ":" in coll else "main")
    raise ValueError(coll)


# ------------------------------------------------------------------------------------------------ kernels
def measure(Y, sel, ks, rng, tol, chunk=400):
    """Winner's quantities for searches on the seed subsets sel (M, n) (shared by all configurations); truth = the mean
    of ALL seeds of Y not in the subset. Returns {k: {name: (M,)}}, the expectation over a uniformly random k-subset
    of configurations, per selection subset:
      d        selection mean - truth mean (the inflation)
      truth    truth mean
      se       SD of the n selection seeds / sqrt(n) (the winner's own standard error; n > 1)
      zero_se  1 if se <= tol
      above1   1 if d > se (the report is more than one own standard error above the truth)
      tmiss    1 if d > t_{0.975, n-1} se (the truth lies below the winner's own 95% t-interval)
      s_held   SD of the winner's truth seeds (its own seed SD on held-out seeds; at least 2 truth seeds)."""
    C, S = Y.shape; M, n = sel.shape; nt = S - n; tot = Y.sum(1); tot2 = (Y * Y).sum(1); acc = {k: {} for k in ks if k <= C}
    W = {k: c6.rank_weights(C, k) for k in acc}
    for c0 in range(0, M, chunk):
        Ys = Y[:, sel[c0:c0 + chunk]].transpose(1, 0, 2); sx = Ys.sum(2); X = sx / n; T = (tot[None, :] - sx) / nt; d = X - T
        vals = {"d": d, "truth": T}
        if n > 1:
            se = Ys.std(2, ddof=1) / math.sqrt(n)
            vals.update({"se": se, "zero_se": (se <= tol).astype(float), "above1": (d > se + tol).astype(float), "tmiss": (d > c6.tcrit(n - 1) * se + tol).astype(float)})
        if nt > 1:
            vals["s_held"] = np.sqrt(np.maximum((tot2[None, :] - (Ys * Ys).sum(2) - nt * T * T) / (nt - 1), 0.0))
        order = c6.tie_order(X, rng, tol)
        for a, v in vals.items():
            sv = np.take_along_axis(v, order, 1)
            for k in acc: acc[k].setdefault(a, []).append(sv @ W[k])
    return {k: {a: np.concatenate(v) for a, v in d_.items()} for k, d_ in acc.items()}


def subsets(S, n, rng, max_enum=300, n_rand=0):
    """(array (M, n) of seed subsets, exhaustive?). All C(S, n) subsets when there are at most max_enum, else n_rand random ones."""
    if math.comb(S, n) <= max_enum: return np.array(list(itertools.combinations(range(S), n))), True
    return np.argsort(rng.random((n_rand, S)), 1)[:, :n], False


def formula(YA, ks, ns):
    """Normal-theory prediction e_k * (sw2 / n) / sqrt(sb2 + sw2 / n) with the variance components of YA. {(k, n): value} (raw units)."""
    an = c6.anova1(YA); sw2, sb2 = an["sw2"], an["sb2"]
    return {(k, n): (ek(k) * (sw2 / n) / math.sqrt(sb2 + sw2 / n) if sw2 > 0 else 0.0) for k in ks for n in ns}, an


def vr_crossfit(Y, P, Q, rng, q=4):
    """Top-quarter variance ratio, cross-fitted: the best C // q configurations by the mean of seeds P (ties at random),
    their mean seed variance on seeds Q divided by the mean seed variance of all configurations on Q."""
    C = Y.shape[0]; top = np.lexsort((rng.random(C), -Y[:, P].mean(1)))[: C // q]; vq = Y[:, Q].var(1, ddof=1); m = vq.mean()
    return float(vq[top].mean() / m) if m > 0 else float("nan")


def batch_se(v, nb=10):
    """Monte Carlo standard error of the mean of v from nb batches."""
    v = np.asarray(v, float)
    if v.size < 2 * nb: return float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else 0.0
    b = np.array([x.mean() for x in np.array_split(v, nb)]); return float(b.std(ddof=1) / math.sqrt(nb))


def batch_means(v, nb=10):
    return np.array([x.mean() for x in np.array_split(np.asarray(v, float), nb)])


def med_ci(v, env, B=4000, seed=7):
    """median over landscapes with the environment-resampled 95% percentile interval (rev6_common.cboot)."""
    return c6.cboot(v, env, stat=np.nanmedian, B=B, seed=seed)


def mean_ci(v, env, B=4000, seed=7):
    return c6.cboot(v, env, stat=np.nanmean, B=B, seed=seed)
