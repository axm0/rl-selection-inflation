"""Stand-in defaults ranked on seeds other than the one that scores them (Section 5, Appendix F).

Table F3 ranks a landscape's configurations by their mean over all seeds and scores the default on the same seeds, so
a default from the top tenth profits from its own selection. Here the band is chosen on all seeds but one and the
default is scored on the seed left out, averaged over the seeds. The tuned winner is best of 16 on n seeds, with its
held-out mean over all other seeds; unlike in Table F3 the default stays in the search space.

Prints, for each dataset, band and n: landscapes in which the winner is on average no better than the default on
held-out seeds, and the median share of the reported improvement that is inflation. Saves nothing.

Usage: python -I pilots/rev18_default_ranking.py RL-1|RL-2 [seed]     (RL-1: ARLBench, RL-2: Risk-Aware ARLBench)
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import sys
import numpy as np
import rev6_common as c6

BANDS = [(0.45, 0.55), (0.70, 0.80), (0.80, 0.90), (0.85, 0.95), (0.90, 1.00)]
K, R, TIES = 16, 3000, 5


def band_members(mean, lo, hi, rng):
    order = np.lexsort((rng.random(mean.size), mean)); rank = np.empty(mean.size)
    rank[order] = np.arange(mean.size) / (mean.size - 1)
    return (rank >= lo) & (rank <= hi)


def main(coll, seed):
    L = c6.load(coll); out = {}
    for i, (name, env, Y) in enumerate(L):
        rng = np.random.default_rng([1800, seed, i]); S = Y.shape[1]; tol = 1e-9 * max(float(np.ptp(Y)), 1e-12)
        default = {}
        for b in BANDS:
            default[b, "all seeds"] = np.mean([Y[band_members(Y.mean(1), *b, rng)].mean() for _ in range(TIES)])
            default[b, "other seeds"] = np.mean([Y[band_members(np.delete(Y, s, 1).mean(1), *b, rng), s].mean() for s in range(S) for _ in range(TIES)])
        for n in (3, 5):
            sel = np.zeros((R, S)); np.put_along_axis(sel, np.argsort(rng.random((R, S)), 1)[:, :n], 1.0, 1)
            score = sel @ Y.T / n; held = (1 - sel) @ Y.T / (S - n)
            w = c6.winner_expect(score, {"score": score, "held": held}, [K], rng, tol)[K]
            reported, true = w["score"].mean(), w["held"].mean()
            for key, d in default.items():
                worse, shares = out.setdefault((n,) + key, [0, []]); out[(n,) + key][0] = worse + int(true <= d)
                if reported > d: shares.append((reported - true) / (reported - d))
    for (n, b, how), (worse, shares) in sorted(out.items()):
        print(f"{coll} best of {K} on {n} seeds, default from {b[0]:.2f}-{b[1]:.2f}, ranked on {how:11s}: no better in {worse:2d} of {len(L)}; share {np.median(shares):.2f} over {len(shares)} landscapes")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
