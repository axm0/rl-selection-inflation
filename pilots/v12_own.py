"""Shared pieces of the separate recomputations in v12_own_checks.py.

Written apart from the analysis scripts (rev*.py, second_implementation, third_implementation): own reading of the raw
CSV files (the loader of v10_own_recompute.py, repeated here so that this module can be imported), own search replay.
Nothing here imports another script of the release.
"""
import csv, glob, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
SIX = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]


def floor_rule(final, pool):
    """final: (C, S) with NaN where missing; pool: all values that define the floor (first quartile minus three
    interquartile ranges); missing values are set to the floor and lower values are raised to it."""
    v = pool[np.isfinite(pool)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(final), final, fl), fl)


def need_data():
    """Stop before any saved output is opened if the datasets are missing or incomplete."""
    n = [len(glob.glob(os.path.join(DATA, *d, "*.csv"))) for d in (("arlbench", "landscapes"), ("risk_arlbench", "dataset"))]
    if n[0] < 42 or n[1] < 22: raise SystemExit("ARLBench or Risk-Aware ARLBench is missing. Run: python data/fetch.py   (or set DATA_DIR)")


def load_arlbench():
    """{name: (environment, algorithm, (256, 10) final returns)}; file <environment>_<algorithm>.csv."""
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, "arlbench", "landscapes", "*.csv"))):
        name = os.path.basename(f)[:-4]; env, alg = name.rsplit("_", 1); rows = []
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                try: p = float(r["performance"])
                except ValueError: p = float("nan")
                rows.append((int(r["config_id"]), int(float(r["training_steps"])), int(r["seed"]), p))
        a = np.array(rows, float); cfg = np.unique(a[:, 0]); steps = np.unique(a[:, 1]); seeds = np.unique(a[:, 2])
        final = np.full((len(cfg), len(seeds)), np.nan); last = a[a[:, 1] == steps.max()]
        final[np.searchsorted(cfg, last[:, 0]), np.searchsorted(seeds, last[:, 2])] = last[:, 3]
        out[name] = (env, alg, floor_rule(final, a[:, 3]))
    return out


def load_risk():
    """{name: (environment, algorithm, (C, 50) final returns)}; file <algorithm>_<environment>.csv. The 19 landscapes
    of the paper: files in which every return is zero are left out, and of two files with identical contents the
    one named ..._xland_... is kept."""
    raw = {}
    for f in sorted(glob.glob(os.path.join(DATA, "risk_arlbench", "dataset", "*.csv"))):
        name = os.path.basename(f)[:-4]; rows = []
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                rows.append([float(x) if x.strip().lower() not in ("nan", "") else float("nan") for x in r["performance"].strip().strip("[]").replace("\n", " ").split(",")])
        raw[name] = np.array(rows, float)
    keep = {}
    for name, Y in raw.items():
        if np.all(Y[np.isfinite(Y)] == 0): continue
        twin = name.replace("_minigrid_", "_xland_")
        if "_minigrid_" in name and twin in raw and raw[twin].shape == Y.shape and np.array_equal(raw[twin], Y, equal_nan=True): continue
        alg, env = name.split("_", 1); keep[name] = (env, alg, floor_rule(Y, Y))
    return keep


def load(which):
    return load_arlbench() if which == "arlbench" else load_risk()


def rank_weights(C, k):
    """w[j]: probability that the configuration at descending rank j of C is the best of a uniformly random k-subset."""
    w = np.zeros(C); w[0] = k / C
    for j in range(1, C - k + 1): w[j] = w[j - 1] * (C - j - k + 1) / (C - j)
    return w


def tie_weights(score, w, tol):
    """Probability that each configuration is the winner of a random k-subset when exact ties (scores equal within
    tol) are broken uniformly at random: each member of a tied group gets the mean of the rank weights that the group
    occupies. No random numbers. score: (C,), w: rank weights -> (C,) in the order of score."""
    q = np.round(score / tol) if tol > 0 else score; o = np.argsort(-q, kind="stable"); qs = q[o]
    start = np.r_[0, np.flatnonzero(np.diff(qs) != 0) + 1]; cw = np.r_[0.0, np.cumsum(w)]; end = np.r_[start[1:], len(qs)]
    grp = (cw[end] - cw[start]) / (end - start); out = np.empty(len(qs)); out[o] = np.repeat(grp, end - start)
    return out


def order_desc(score, rng, tol):
    """Row-wise descending order of score (M, C); scores equal after rounding to tol are ordered at random."""
    q = np.round(score / tol) if tol > 0 else score
    return np.lexsort((rng.random(q.shape), -q), axis=1)


def e_max(k):
    """Expected largest of k standard normal draws, by quadrature."""
    x = np.linspace(-10, 10, 200001); pdf = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    return float(np.trapezoid(x * k * pdf * cdf ** (k - 1), x))


def pooled_sd(Y): return float(math.sqrt(Y.var(1, ddof=1).mean()))


def anova(Y):
    """One-way ANOVA of a (C, S) table: (between-configuration variance component, within-configuration variance)."""
    C, S = Y.shape; msw = Y.var(1, ddof=1).mean(); msb = S * Y.mean(1).var(ddof=1)
    return max((msb - msw) / S, 0.0), msw


def env_boot(values, envs, B, seed, stat=np.median):
    """Percentile range (2.5, 97.5) of a statistic over landscapes when whole environments are resampled with
    replacement. Direct version: each resample lists its landscapes with multiplicity."""
    v = np.asarray(values, float); uniq = sorted(set(envs)); idx = [np.flatnonzero(np.array(envs) == u) for u in uniq]
    rng = np.random.default_rng(seed); out = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(uniq), len(uniq)); out[b] = stat(v[np.concatenate([idx[i] for i in pick])])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def env_boot_median(values, envs, B, seed, chunk=20000):
    """The same range for the median, vectorised: per resample the number of times each environment is drawn gives a
    weight to each landscape, and the median is the mean of the two middle order statistics of the weighted list."""
    v = np.asarray(values, float); uniq = sorted(set(envs)); e = np.array([uniq.index(x) for x in envs]); order = np.argsort(v, kind="stable"); vs = v[order]; es = e[order]
    rng = np.random.default_rng(seed); out = []
    for _ in range(B // chunk):
        cnt = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)), size=chunk); cs = np.cumsum(cnt[:, es], 1); n = cs[:, -1]
        out.append((vs[(cs > ((n - 1) // 2)[:, None]).argmax(1)] + vs[(cs > (n // 2)[:, None]).argmax(1)]) / 2)
    out = np.concatenate(out); return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def env_boot_exact(values, envs, levels=(0.025, 0.975)):
    """The environment-resampling distribution of the median over landscapes, without resampling error.

    E environments are drawn with replacement; the resampled list holds every landscape of each drawn environment, and
    its median is the mean of its two middle order statistics (the same one when the list has an odd length). For
    landscapes sorted by value, let N_i be the number of resampled landscapes among the first i + 1. The lower middle
    order statistic is at most the i-th value iff N_i > (n - 1) // 2, the upper one at most the j-th iff N_j > n // 2.
    The joint distribution of (N_i, N_j, n) over E independent draws is built draw by draw, which gives the joint
    distribution of the two middle order statistics and so of the median. Returns the quantiles at `levels` (the
    smallest value whose cumulative probability reaches the level) and the total probability (1 up to rounding)."""
    v = np.asarray(values, float); uniq = sorted(set(envs)); E = len(uniq); e = np.array([uniq.index(x) for x in envs]); order = np.argsort(v, kind="stable"); vs = v[order]; es = e[order]; n_l = len(vs)
    size = np.bincount(es, minlength=E); below = np.cumsum(np.eye(E, dtype=int)[es], 0)            # below[i, e]: landscapes of e among the first i + 1
    nmax = int(np.sort(size)[::-1][:1][0]) * E
    def joint_cdf(i, j):
        P = {}; P0 = np.zeros((nmax + 1, nmax + 1, nmax + 1)) if len(set(size)) > 1 else np.zeros((nmax + 1, nmax + 1, 1)); P0[0, 0, 0] = 1.0; fixed = P0.shape[2] == 1
        steps = {}
        for en in range(E):
            key = (int(below[i, en]), int(below[j, en]), 0 if fixed else int(size[en])); steps[key] = steps.get(key, 0) + 1.0 / E
        for _ in range(E):
            Q = np.zeros_like(P0)
            for (da, db, dn), p in steps.items():
                Q[da:, db:, dn:] += p * P0[: P0.shape[0] - da, : P0.shape[1] - db, : P0.shape[2] - dn]
            P0 = Q
        tot = 0.0
        for nn in range(P0.shape[2]):
            n = int(size[0]) * E if fixed else nn
            if n == 0: continue
            tot += P0[(n - 1) // 2 + 1:, n // 2 + 1:, nn].sum()
        return tot
    F = np.zeros((n_l, n_l))
    for j in range(n_l):
        for i in range(j + 1): F[i, j] = joint_cdf(i, j)
        F[j + 1:, j] = F[j, j]
    med = []; pr = []
    for j in range(n_l):
        for i in range(j + 1):
            p = F[i, j] - (F[i - 1, j] if i > 0 else 0.0) - (F[i, j - 1] if j > 0 else 0.0) + (F[i - 1, j - 1] if i > 0 and j > 0 else 0.0)
            if p > 1e-15: med.append((vs[i] + vs[j]) / 2); pr.append(p)
    med = np.array(med); pr = np.array(pr); oo = np.argsort(med, kind="stable"); cp = np.cumsum(pr[oo])
    return [float(med[oo][min(np.searchsorted(cp, lv - 1e-12), len(cp) - 1)]) for lv in levels], float(cp[-1])
