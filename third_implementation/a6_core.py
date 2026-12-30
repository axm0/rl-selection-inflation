"""Separate check core: explicit search loops. Imports nothing from pilots/.
Tie rule (here): the k configurations of a search are held in uniformly random draw order; the winner is the FIRST
configuration whose score is within tol = 1e-9 * range of the row maximum. Because the draw order is exchangeable and
independent of the scores, this is a uniformly random choice among tied leaders, with no extra random key."""
import math
import numpy as np
from scipy import integrate, stats


def emax(k):
    """E[max of k iid N(0,1)] by quadrature of 1 - Phi^k (tail formula), not the density form."""
    f = lambda x: (1 - stats.norm.cdf(x) ** k) if x >= 0 else -(stats.norm.cdf(x) ** k)
    return integrate.quad(f, -12, 0)[0] + integrate.quad(f, 0, 12)[0]


def draw_cfgs(rng, R, C, K):
    """(R, K) distinct configuration indices in uniformly random order."""
    return np.argsort(rng.random((R, C)), axis=1)[:, :K]


def draw_seeds(rng, R, S):
    """(R, S) independent uniform permutations of the seed indices."""
    return np.argsort(rng.random((R, S)), axis=1)


def first_max(score, tol):
    """index of the first entry within tol of the row maximum."""
    return np.argmax(score >= score.max(1, keepdims=True) - tol, axis=1)


def cluster_boot(vals, clusters, stat=np.median, B=4000, seed=606):
    """percentile bootstrap, whole clusters resampled. (point, lo, hi)."""
    v = np.asarray(vals, float); cl = np.asarray(clusters); u = sorted(set(cl.tolist())); g = [np.flatnonzero(cl == x) for x in u]
    rng = np.random.default_rng(seed); out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(u), len(u)); out[b] = stat(v[np.concatenate([g[i] for i in pick])])
    return float(stat(v)), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def welch_p(d, va, vb, na, nb):
    """two-sided Welch p-value; returns (p, ok) with ok False where the standard error is zero."""
    a = va / na; b = vb / nb; se2 = a + b; ok = se2 > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        t = d / np.sqrt(np.where(ok, se2, 1.0)); df = se2 ** 2 / np.where(ok, a ** 2 / (na - 1) + b ** 2 / (nb - 1), 1.0)
        p = 2 * stats.t.sf(np.abs(t), np.where(ok, df, 1.0))
    return p, ok


def bse(x, nb=20):
    """Monte Carlo standard error of the mean of x from nb batch means."""
    b = np.array([c.mean() for c in np.array_split(np.asarray(x, float), nb)]); return float(b.std(ddof=1) / math.sqrt(nb))
