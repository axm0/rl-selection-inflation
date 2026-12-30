"""Shared helpers of the second implementation, written separately from pilots/rev6_common.py (nothing imported from pilots/)."""
import math, sys, time
import numpy as np
from scipy.special import gammaln
from scipy.stats import norm, t as tdist, spearmanr
import os as _os
SC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SC)      # this directory; the repository root
DATA = _os.path.abspath(_os.environ.get("DATA_DIR") or ROOT + "/data")                          # datasets: $DATA_DIR, else <repository>/data
T0 = time.time()

def need_cache():
    """Stop before a saved output is opened if a5_load.py has not been run."""
    if not all(_os.path.exists(SC + f) for f in ("/rl1.npz", "/rl2.npz")): raise SystemExit("run second_implementation/a5_load.py first")

def load(coll, floor="all"):
    """[(name, env, Y)] after the floor rule. RL-1: floor from all checkpoints ('all', the original) or final returns ('fin')."""
    z = np.load(SC + ("/rl1.npz" if coll == "RL-1" else "/rl2.npz")); names = sorted({k.split("|")[0] for k in z.files}); out = []
    for n in names:
        raw = z[n + "|raw"]; fl = z[n + "|fl"]; f = fl[0] if (coll == "RL-1" and floor == "all") else fl[-1]
        Y = np.maximum(np.where(np.isfinite(raw), raw, f), f)
        if coll == "RL-2":
            if np.ptp(Y.mean(1)) < 1e-9: continue                 # constant landscapes
            if n == "ppo_minigrid_door_key": continue             # byte-identical copy of ppo_xland_door_key (checked by sha1 in a5_load.log)
        out.append((n, n.rsplit("_", 1)[0] if coll == "RL-1" else n.split("_", 1)[1], Y))
    return out

def emax(k, h=1e-4):
    """E[max of k iid N(0,1)] via E[M] = int_0^inf (1 - F^k) - int_-inf^0 F^k (a different formula from the main code)."""
    x = np.arange(0, 12 + h, h); return float(np.trapezoid(1 - norm.cdf(x) ** k, x) - np.trapezoid(norm.cdf(-x) ** k, x))

def kweights(C, k):
    """P(the item at descending rank j of C is the maximum of a uniform random k-subset) = C(C-1-j, k-1) / C(C, k)."""
    j = np.arange(C); w = np.zeros(C); ok = (C - 1 - j) >= (k - 1); a = C - 1 - j[ok]
    w[ok] = np.exp(gammaln(a + 1) - gammaln(k) - gammaln(a - k + 2) - (gammaln(C + 1) - gammaln(k + 1) - gammaln(C - k + 1)))
    return w

def rand_order(score, rng, tol):
    """Descending order per row with ties (scores equal after rounding to tol) in uniformly random order: shuffle columns, then stable sort."""
    R, C = score.shape; q = np.round(score / tol) if tol > 0 else score
    p = np.argsort(rng.random((R, C)), axis=1); qs = np.take_along_axis(q, p, 1); o = np.argsort(-qs, axis=1, kind="stable")
    return np.take_along_axis(p, o, 1)

def exact_k(score, vals, ks, rng, tol):
    """E over a uniform k-subset of vals[winner], per row. vals: dict name -> (R, C)."""
    C = score.shape[1]; o = rand_order(score, rng, tol); sv = {a: np.take_along_axis(v, o, 1) for a, v in vals.items()}
    return {k: {a: v @ kweights(C, k) for a, v in sv.items()} for k in ks}

def draw_subsets(R, M, C, k, rng):
    """(R, M, k) indices, uniform k-subsets in random order (with-replacement draws, rows with a repeat rejected); and the validity mask (R, M)."""
    idx = rng.integers(0, C, (R, M, k)); s = np.sort(idx, axis=2); ok = (np.diff(s, axis=2) != 0).all(2)
    return idx, ok

def explicit_k(score, vals, k, M, rng, tol):
    """Explicit search loop: for every row, M random k-subsets, winner = largest rounded score, first in (random) draw order among ties.
    Returns {name: (sum over valid searches)}, number of valid searches, and the winner index array / mask for further use."""
    R, C = score.shape; idx, ok = draw_subsets(R, M, C, k, rng); q = np.round(score / tol) if tol > 0 else score
    qs = np.take_along_axis(q[:, None, :], idx.reshape(R, 1, M * k), 2).reshape(R, M, k) if False else q[np.arange(R)[:, None, None], idx]
    w = np.take_along_axis(idx, qs.argmax(2)[:, :, None], 2)[:, :, 0]                                  # (R, M) winner config index
    out = {a: float((v[np.arange(R)[:, None], w] * ok).sum()) for a, v in vals.items()}
    return out, int(ok.sum()), w, ok, idx

def pooled_sd(Y): return math.sqrt(Y.var(1, ddof=1).mean())

def anova1(X):
    C, S = X.shape; msw = float(X.var(1, ddof=1).mean()); msb = float(S * X.mean(1).var(ddof=1)); sb2 = max((msb - msw) / S, 0.0)
    return msw, msb, sb2

def formula_a(sw2, sb2, k, n, ek):
    return ek[k] * (sw2 / n) / math.sqrt(sb2 + sw2 / n) if sw2 > 0 else 0.0

def cboot(v, cl, stat=np.median, B=4000, seed=5):
    v = np.asarray(v, float); cl = np.asarray(cl); u = sorted(set(cl)); g = [np.flatnonzero(cl == x) for x in u]; rng = np.random.default_rng(seed)
    bs = [stat(v[np.concatenate([g[i] for i in rng.integers(0, len(u), len(u))])]) for _ in range(B)]
    return float(stat(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

class Log:
    def __init__(self, path): self.f = open(path, "w")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a); print(s, flush=True); self.f.write(s + "\n"); self.f.flush()
