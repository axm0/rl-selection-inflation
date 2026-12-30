"""How much do the search comparisons depend on how noisy "truth" is?

Run from the project root:  python -I -B pilots/rev5_truth_noise.py
Writes pilots/out/rev5_truth_noise.json and pilots/out/rev5_truth_noise.log.

Loaders (imported, not copied):
  RL-1  arl_v2.load                 floor = Q1 - 3*IQR of all finite values of the landscape (all checkpoints);
                                    missing / non-finite runs set to the floor; values below the floor clipped to it.
                                    This is also the loader arl_alloc_v2.py and metric_robustness.py use.
  RL-2  arl_shrink_v2.load_rl2      same floor rule on the final returns. It is line-for-line the same rule as
                                    arl_rep50.load; arl_rep50 itself cannot be imported because it runs its whole
                                    analysis and rewrites pilots/out/arl_rep50.json at import time.
        rl2_files.rl2_files         the de-duplicated file list; constant landscapes are skipped as in arl_rep50.py.

Part (a), RL-2 (19 landscapes, 318-512 configurations x 50 seeds, final returns).
  One repetition, exactly as arl_rep50.py section D: a random permutation of the 50 seeds; the first 25 are the
  selection pool A and the last 25 the held-out pool H; a random permutation of the configurations ("order").
  A strategy with n seeds per configuration at a budget of B full runs looks at the first B // n configurations of
  the order on seeds A[:n] and picks the one with the best mean final return (first in order on ties).
  New here: the pick is scored against FOUR truths in the same repetition, the mean over the first m held-out seeds
  H[:m] for m = 25, 10, 5, 2 (nested, always disjoint from A). Score = percentile rank of the chosen
  configuration's truth-m mean among all configurations' truth-m means, (rank - 1) / (C - 1), average ranks on ties.
  The picks are identical across m; only the yardstick changes.

Part (b), RL-1 (42 landscapes, 256 configurations x 10 seeds x 10 checkpoints).
  One repetition, exactly as arl_v2.py: a random permutation of the 10 seeds, A = perm[:5]; one random order of
  the configurations. One-seed strategies use seed A[0] = perm[0] only:
     RS1  one-seed random search: the first B configurations, best final return.
     SH3  successive halving, reduction factor 3, rungs at checkpoints 1, 3, 10 (10/30/100% of training): start
          from the first int(B / (0.1 + 0.2/3 + 0.7/9)) configurations, keep the best third at checkpoint 1, the
          best third of those at checkpoint 3, pick the best final return. Ties are broken by search order (stable
          sort), as in arl_alloc_v2.sh_pick and metric_robustness.py; arl_v2.py uses numpy's default unstable sort.
  Truth-m = mean final return over perm[10 - m:], for m = 2, 3, 5, 7, 9 (nested). m = 5 is the original truth
  (perm[5:]); m = 9 is every seed not used for selection (perm[1:]).
  Extra: random search with 2 and 3 seeds per configuration (seeds perm[:2], perm[:3]) minus RS1, scored with the
  original truth (perm[5:], 5 seeds) and with every seed neither strategy used (perm[2:], 8 seeds; perm[3:], 7 seeds).

Summaries: per landscape the mean over repetitions; across landscapes the mean, the median and the number of
landscapes with a positive difference; 95% percentile-bootstrap intervals that resample ENVIRONMENTS (all landscapes
of an environment together; RL-1 environment = file name without the algorithm suffix, RL-2 environment = file name
without the algorithm prefix, as in arl_v2.py and arl_rep50.py), 4000 resamples. Monte Carlo standard errors: per
landscape sd(per-repetition paired difference) / sqrt(R); for the across-landscape mean sqrt(sum se^2) / L; for the
median and the positive count, 2000 parametric redraws of the landscape values from their Monte Carlo errors.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import sys, os
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import glob, json, time
import numpy as np
from scipy.stats import rankdata
from arl_v2 import load as load_rl1
from arl_shrink_v2 import load_rl2
from rl2_files import rl2_files

SEED = 5051
R_RL2, R_RL1, CHUNK, NBOOT = 20000, 20000, 250, 4000
BUDGETS2, NS2, TRUTH2 = (15, 30, 60, 120, 240), (1, 2, 3, 5, 10), (25, 10, 5, 2)
BUDGETS1, NS1, TRUTH1 = (15, 30, 60), (1, 2, 3, 5), (2, 3, 5, 7, 9)
PER_SH = 0.1 + 0.2 / 3 + 0.7 / 9
OUT = os.path.join(ROOT, "pilots", "out")


# ---------------------------------------------------------------- shared helpers (also imported by rev5_regret.py)
def perms(rng, r, n):
    """r independent uniform permutations of range(n), shape (r, n)"""
    return rng.permuted(np.tile(np.arange(n), (r, 1)), axis=1)


def rl1_files():
    return sorted(glob.glob(os.path.join(_paths.DATA, "arlbench/landscapes/*.csv")))


def rl1_landscapes():
    """(name, environment, Y[C, S, T], clip fraction) for the non-constant RL-1 landscapes"""
    for f in rl1_files():
        Y, clip, _ = load_rl1(f)
        if np.ptp(Y[:, :, -1]) < 1e-12:
            continue
        name = os.path.basename(f)[:-4]
        yield name, name.rsplit("_", 1)[0], Y, clip


def rl2_landscapes():
    """(name, environment, Y[C, S]) for the non-constant RL-2 landscapes"""
    for f in rl2_files(os.path.join(_paths.DATA, "risk_arlbench/dataset")):
        Y = load_rl2(f)
        if np.ptp(Y.mean(1)) < 1e-9:
            continue
        name = os.path.basename(f)[:-4]
        yield name, name.split("_", 1)[1], Y


def rl2_chunk(Y, rng, r):
    """r repetitions on an RL-2 landscape. Returns the held-out seed indices H (r, 25) and the picks
    {(budget, n): configuration index (r,)}; all strategies of a repetition share the seed split and the order."""
    C, S = Y.shape
    perm, order, rows = perms(rng, r, S), perms(rng, r, C), np.arange(r)
    A, H = perm[:, : S // 2], perm[:, S // 2:]
    cs = np.cumsum(Y.T[A[:, : max(NS2)]], axis=1)                    # (r, 10, C): running sums over selection seeds
    picks = {}
    for n in NS2:
        mo = np.take_along_axis(cs[:, n - 1, :] / n, order, axis=1)  # n-seed means, in search order
        for B in BUDGETS2:
            k = B // n
            if 1 <= k <= C:
                picks[(B, n)] = order[rows, np.argmax(mo[:, :k], axis=1)]
    return H, picks


def rl1_chunk(Y, rng, r):
    """r repetitions on an RL-1 landscape. Returns the seed permutations (r, 10) and the picks
    {(budget, "RS1" | "RS2" | "RS3" | "RS5" | "SH3"): configuration index (r,)}."""
    C, S, T = Y.shape
    perm, order, rows = perms(rng, r, S), perms(rng, r, C), np.arange(r)
    cs = np.cumsum(Y[:, :, -1].T[perm[:, : S // 2]], axis=1)         # (r, 5, C)
    picks = {}
    for n in NS1:
        mo = np.take_along_axis(cs[:, n - 1, :] / n, order, axis=1)
        for B in BUDGETS1:
            picks[(B, f"RS{n}")] = order[rows, np.argmax(mo[:, : B // n], axis=1)]
    y1o = np.take_along_axis(Y.transpose(1, 0, 2)[perm[:, 0]], order[:, :, None], axis=1)   # (r, C, T): seed A[0], search order
    for B in BUDGETS1:
        k0 = int(B / PER_SH)
        pos = np.argsort(-y1o[:, :k0, 0], axis=1, kind="stable")[:, : max(1, k0 // 3)]
        s3 = np.take_along_axis(y1o[:, :, 2], pos, axis=1)
        pos = np.take_along_axis(pos, np.argsort(-s3, axis=1, kind="stable")[:, : max(1, pos.shape[1] // 3)], axis=1)
        fin = np.take_along_axis(y1o[:, :, -1], pos, axis=1)
        picks[(B, "SH3")] = order[rows, pos[rows, np.argmax(fin, axis=1)]]
    return perm, picks


def self_test(log):
    """the vectorised picks must equal a plain loop written the way arl_v2.py / arl_alloc_v2.py / arl_rep50.py write it"""
    name, _, Y, _ = next(rl1_landscapes()); C, S, T = Y.shape
    perm, picks = rl1_chunk(Y, np.random.default_rng(1), 40)
    order_all = perms(np.random.default_rng(1), 40, S)               # replay the generator to recover the orders
    rng = np.random.default_rng(1); perm2 = perms(rng, 40, S); order = perms(rng, 40, C)
    assert np.array_equal(perm, perm2) and np.array_equal(perm, order_all)
    for i in range(40):
        A = perm[i, :5]; o = order[i]; y1 = Y[:, A[0], :]
        for B in BUDGETS1:
            for n in NS1:
                idx = o[: B // n]
                assert picks[(B, f"RS{n}")][i] == idx[np.argmax(Y[idx][:, A[:n], -1].sum(1))], (B, n, i)
            idx = o[: int(B / PER_SH)]
            for rg in (1, 3):
                idx = idx[np.argsort(-y1[idx, rg - 1], kind="stable")[: max(1, len(idx) // 3)]]
            assert picks[(B, "SH3")][i] == idx[np.argmax(y1[idx, -1])], (B, "SH3", i)
    name2, _, Y2 = next(rl2_landscapes()); C, S = Y2.shape
    H, picks = rl2_chunk(Y2, np.random.default_rng(2), 40)
    rng = np.random.default_rng(2); perm = perms(rng, 40, S); order = perms(rng, 40, C)
    assert np.array_equal(H, perm[:, 25:])
    for i in range(40):
        A = perm[i, :25]; o = order[i]
        for (B, n), p in picks.items():
            idx = o[: B // n]
            assert p[i] == idx[np.argmax(np.cumsum(Y2[idx][:, A[:n]], axis=1)[:, -1])], (B, n, i)
    log(f"self-test passed: vectorised picks equal the loop implementation on {name} and {name2} (40 repetitions each)")


class Boot:
    """percentile bootstrap over environments; the same resamples are used for every quantity"""

    def __init__(self, env, seed, n=NBOOT):
        env = np.asarray(env); envs = sorted(set(env)); E = len(envs)
        M = (env[None, :] == np.array(envs)[:, None]).astype(float)          # (E, L)
        draws = np.random.default_rng(seed).integers(0, E, (n, E))
        cnt = np.zeros((n, E)); np.add.at(cnt, (np.arange(n)[:, None], draws), 1)
        self.W = cnt @ M; self.L = len(env); self.E = E                       # (n, L) how often each landscape is drawn

    def mean(self, v):
        b = (self.W @ v) / self.W.sum(1)
        return [float(np.mean(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]

    def median(self, v):
        o = np.argsort(v, kind="stable"); vs = v[o]; cw = np.cumsum(self.W[:, o], axis=1); n = cw[:, -1]
        lo = (cw > ((n - 1) // 2)[:, None]).argmax(1); hi = (cw > (n // 2)[:, None]).argmax(1)
        b = (vs[lo] + vs[hi]) / 2
        return [float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def summarise(v, se, boot, mc_rng):
    """v, se: per-landscape values and their Monte Carlo standard errors"""
    v = np.asarray(v, float); se = np.asarray(se, float); L = len(v)
    sim = v[None, :] + se[None, :] * mc_rng.standard_normal((2000, L))
    return {"mean": boot.mean(v), "median": boot.median(v), "n_pos": int((v > 0).sum()), "n": L,
            "mc_se_mean": float(np.sqrt((se ** 2).sum()) / L), "mc_se_median": float(np.median(sim, axis=1).std()),
            "mc_sd_n_pos": float((sim > 0).sum(1).std()), "n_within_2se_of_zero": int((np.abs(v) < 2 * se).sum()),
            "min": float(v.min()), "max": float(v.max())}


def fm(s, key="mean"):
    return "%+.3f [%+.3f, %+.3f]" % tuple(s[key])


def mse(x):
    """mean and Monte Carlo standard error of a per-repetition vector"""
    return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))


# ---------------------------------------------------------------- part (a)
def run_rl2(log):
    per = {}
    for li, (name, env, Y) in enumerate(rl2_landscapes()):
        C = Y.shape[0]; rng = np.random.default_rng([SEED, 2, li]); acc = {}
        for _ in range(R_RL2 // CHUNK):
            H, picks = rl2_chunk(Y, rng, CHUNK); rows = np.arange(CHUNK)
            for m in TRUTH2:
                pr = (rankdata(Y.T[H[:, :m]].mean(1), axis=1) - 1) / (C - 1)
                for key, p in picks.items():
                    acc.setdefault((m,) + key, []).append(pr[rows, p])
        acc = {k: np.concatenate(v) for k, v in acc.items()}
        o = {"env": env, "n_cfg": int(C)}
        for (m, B, n), x in acc.items():
            if n == 1:
                o[f"level|m{m}|B{B}|n1"] = mse(x)
            else:
                o[f"diff|m{m}|B{B}|n{n}"] = mse(x - acc[(m, B, 1)])
                if m != 25:   # paired change of the difference when truth is degraded from 25 to m seeds
                    o[f"shift|m{m}|B{B}|n{n}"] = mse((x - acc[(m, B, 1)]) - (acc[(25, B, n)] - acc[(25, B, 1)]))
        per[name] = o; log(f"  RL-2 {name} done")
    return per


# ---------------------------------------------------------------- part (b)
def run_rl1(log):
    per = {}
    for li, (name, env, Y, clip) in enumerate(rl1_landscapes()):
        C = Y.shape[0]; Yf = Y[:, :, -1]; rng = np.random.default_rng([SEED, 1, li]); acc = {}
        for _ in range(R_RL1 // CHUNK):
            perm, picks = rl1_chunk(Y, rng, CHUNK); rows = np.arange(CHUNK)
            for m in (2, 3, 5, 7, 8, 9):
                pr = (rankdata(Yf.T[perm[:, 10 - m:]].mean(1), axis=1) - 1) / (C - 1)
                for (B, s), p in picks.items():
                    if (s in ("RS1", "SH3") and m in TRUTH1) or (m == 5) or (s == "RS2" and m == 8) or (s == "RS3" and m == 7) or (s == "RS1" and m in (7, 8)):
                        acc.setdefault((m, B, s), []).append(pr[rows, p])
        acc = {k: np.concatenate(v) for k, v in acc.items()}
        o = {"env": env, "clip_frac": float(clip)}
        for B in BUDGETS1:
            for m in TRUTH1:
                o[f"level|m{m}|B{B}|RS1"] = mse(acc[(m, B, "RS1")])
                o[f"diff|m{m}|B{B}|SH3"] = mse(acc[(m, B, "SH3")] - acc[(m, B, "RS1")])
            o[f"shift|m9-m5|B{B}|SH3"] = mse((acc[(9, B, "SH3")] - acc[(9, B, "RS1")]) - (acc[(5, B, "SH3")] - acc[(5, B, "RS1")]))
            for n in (2, 3, 5):
                o[f"diff|m5|B{B}|RS{n}"] = mse(acc[(5, B, f"RS{n}")] - acc[(5, B, "RS1")])
            for n, m in ((2, 8), (3, 7)):
                d_all = acc[(m, B, f"RS{n}")] - acc[(m, B, "RS1")]
                o[f"diff|m{m}|B{B}|RS{n}"] = mse(d_all)
                o[f"shift|m{m}-m5|B{B}|RS{n}"] = mse(d_all - (acc[(5, B, f"RS{n}")] - acc[(5, B, "RS1")]))
        per[name] = o; log(f"  RL-1 {name} done")
    return per


def col(per, key):
    names = list(per)
    return np.array([per[n][key][0] for n in names]), np.array([per[n][key][1] for n in names])


if __name__ == "__main__":
    t0 = time.time(); logf = open(os.path.join(OUT, "rev5_truth_noise.log"), "w")

    def log(s=""):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    log(f"rev5_truth_noise.py  seed {SEED}  repetitions per landscape: RL-2 {R_RL2}, RL-1 {R_RL1}  bootstrap resamples {NBOOT}")
    self_test(log)
    per2 = run_rl2(log); log(f"RL-2 finished at {time.time() - t0:.0f} s")
    per1 = run_rl1(log); log(f"RL-1 finished at {time.time() - t0:.0f} s")
    mc = np.random.default_rng([SEED, 9]); S = {"rl2": {}, "rl1": {}}
    b2 = Boot([per2[n]["env"] for n in per2], seed=SEED + 1); b1 = Boot([per1[n]["env"] for n in per1], seed=SEED + 2)
    for key in per2[next(iter(per2))]:
        if "|" in key:
            S["rl2"][key] = summarise(*col(per2, key), b2, mc)
    for key in per1[next(iter(per1))]:
        if "|" in key:
            S["rl1"][key] = summarise(*col(per1, key), b1, mc)

    # ------------------------------------------------------------ report (a)
    log(f"\n(a) RL-2: {len(per2)} landscapes, {b2.E} environments, {R_RL2} repetitions each.")
    log("    Difference from one seed per configuration in percentile rank of the chosen configuration, by the number of")
    log("    held-out seeds that define truth. Mean over landscapes [95% interval, environments resampled].")
    log("    One-seed level (mean percentile rank) by truth size:")
    for B in BUDGETS2:
        log(f"      budget {B:3d}: " + "  ".join(f"truth {m:2d}: {S['rl2'][f'level|m{m}|B{B}|n1']['mean'][0]:.3f}" for m in TRUTH2))
    for B in BUDGETS2:
        for n in NS2[1:]:
            if f"diff|m25|B{B}|n{n}" not in S["rl2"]:
                continue
            note = "  (one configuration: a random pick)" if B // n == 1 else ""
            log(f"    budget {B:3d}, {n:2d} seeds x {B // n:3d} configurations{note}")
            for m in TRUTH2:
                s = S["rl2"][f"diff|m{m}|B{B}|n{n}"]
                extra = "" if m == 25 else "   change from truth 25: " + fm(S["rl2"][f"shift|m{m}|B{B}|n{n}"])
                log(f"        truth {m:2d}: {fm(s)}  median {s['median'][0]:+.3f}  positive {s['n_pos']:2d}/{s['n']}  MC se {s['mc_se_mean']:.4f}{extra}")
    log("\n    Attenuation: across the cells above, least-squares slope through the origin of (difference with truth m) on (difference with truth 25)")
    cells = [k for k in S["rl2"] if k.startswith("diff|m25|") and int(k.split("|")[2][1:]) // int(k.split("|")[3][1:]) > 1]
    x = np.array([S["rl2"][k]["mean"][0] for k in cells])
    for m in TRUTH2[1:]:
        y = np.array([S["rl2"][k.replace("m25", f"m{m}")]["mean"][0] for k in cells])
        S["rl2"][f"attenuation_slope|m{m}"] = float((x * y).sum() / (x * x).sum())
        log(f"        truth {m:2d}: slope {S['rl2'][f'attenuation_slope|m{m}']:.3f} over {len(cells)} cells; sign differs from truth 25 in {int((np.sign(x) != np.sign(y)).sum())} cells")

    # ------------------------------------------------------------ report (b)
    log(f"\n(b) RL-1: {len(per1)} landscapes, {b1.E} environments, {R_RL1} repetitions each.")
    log("    Successive halving (one seed, reduction factor 3, rungs 10/30/100%) minus one-seed random search, percentile rank.")
    for B in BUDGETS1:
        log(f"    budget {B}: one-seed random search level " + "  ".join(f"truth {m}: {S['rl1'][f'level|m{m}|B{B}|RS1']['mean'][0]:.3f}" for m in TRUTH1))
        for m in TRUTH1:
            s = S["rl1"][f"diff|m{m}|B{B}|SH3"]
            log(f"        truth {m} seeds: mean {fm(s)}  median {fm(s, 'median')}  positive {s['n_pos']}/{s['n']} (MC sd {s['mc_sd_n_pos']:.1f}; {s['n_within_2se_of_zero']} within 2 MC se of zero)  MC se mean {s['mc_se_mean']:.4f} median {s['mc_se_median']:.4f}")
        s = S["rl1"][f"shift|m9-m5|B{B}|SH3"]
        log(f"        change, truth 9 minus truth 5 (paired): mean {fm(s)}  median {fm(s, 'median')}  positive {s['n_pos']}/{s['n']}  MC se mean {s['mc_se_mean']:.4f}")
        inv = np.array([1 / m for m in TRUTH1]); y = np.array([S["rl1"][f"diff|m{m}|B{B}|SH3"]["mean"][0] for m in TRUTH1])
        slope, icpt = np.polyfit(inv, y, 1); S["rl1"][f"extrapolation|B{B}|SH3"] = {"intercept_at_infinite_truth": float(icpt), "slope_per_inverse_seed": float(slope)}
        log(f"        straight line through the five means against 1/(truth seeds): intercept (infinitely many truth seeds) {icpt:+.4f}, slope {slope:+.4f}")
    log("    Extra: random search with 2 or 3 seeds per configuration minus one seed, truth = original 5 held-out seeds, and truth = every seed neither strategy used")
    for B in BUDGETS1:
        for n, m in ((2, 8), (3, 7)):
            a, c, d = S["rl1"][f"diff|m5|B{B}|RS{n}"], S["rl1"][f"diff|m{m}|B{B}|RS{n}"], S["rl1"][f"shift|m{m}-m5|B{B}|RS{n}"]
            log(f"        budget {B}, {n} seeds: truth 5 {fm(a)} (median {a['median'][0]:+.3f}, positive {a['n_pos']}/{a['n']})   truth {m} {fm(c)} (median {c['median'][0]:+.3f}, positive {c['n_pos']}/{c['n']})   change {fm(d)}")
        a = S["rl1"][f"diff|m5|B{B}|RS5"]; log(f"        budget {B}, 5 seeds: truth 5 {fm(a)} (median {a['median'][0]:+.3f}, positive {a['n_pos']}/{a['n']})   (no further seeds exist)")

    # ------------------------------------------------------------ RL-1 next to RL-2, and the landscapes both collections contain
    log("\n    RL-1 (truth 5) next to RL-2 (truth 25, 5, 2): difference from one seed, mean over landscapes; |gap| = distance from the RL-1 value")
    S["toward_rl1"] = {}
    for B in BUDGETS1:
        for n in (2, 3, 5):
            r1 = S["rl1"][f"diff|m5|B{B}|RS{n}"]["mean"][0]; r2 = {m: S["rl2"][f"diff|m{m}|B{B}|n{n}"]["mean"][0] for m in TRUTH2}
            S["toward_rl1"][f"B{B}|n{n}"] = {"rl1_truth5": r1, **{f"rl2_truth{m}": v for m, v in r2.items()}}
            log(f"        budget {B}, {n} seeds: RL-1 {r1:+.3f} | RL-2 truth 25 {r2[25]:+.3f} (gap {abs(r2[25] - r1):.3f})  truth 5 {r2[5]:+.3f} (gap {abs(r2[5] - r1):.3f})  truth 2 {r2[2]:+.3f} (gap {abs(r2[2] - r1):.3f})")
    common = [(n1, "_".join([n1.rsplit("_", 1)[1]] + n1.split("_")[:-1])) for n1 in per1]
    common = [(a, c) for a, c in common if c in per2]
    log(f"    The {len(common)} algorithm-environment pairs present by name in both collections: " + ", ".join(c for _, c in common))
    S["common_pairs"] = {"pairs": common}
    for B in BUDGETS1:
        for n in (2, 3, 5):
            v1 = np.mean([per1[a][f"diff|m5|B{B}|RS{n}"][0] for a, _ in common]); v2 = {m: np.mean([per2[c][f"diff|m{m}|B{B}|n{n}"][0] for _, c in common]) for m in TRUTH2}
            S["common_pairs"][f"B{B}|n{n}"] = {"rl1_truth5": float(v1), **{f"rl2_truth{m}": float(v) for m, v in v2.items()}}
            log(f"        budget {B}, {n} seeds: RL-1 truth 5 {v1:+.3f} | RL-2 truth 25 {v2[25]:+.3f}  truth 10 {v2[10]:+.3f}  truth 5 {v2[5]:+.3f}  truth 2 {v2[2]:+.3f}")

    # ------------------------------------------------------------ recomputed baselines against the original analysis / existing logs
    log("\nBaselines recomputed here against the numbers of the original analysis and its logs (same quantity, same protocol).")
    log("    'differs' = |new - old| > 2 * sqrt(se_new^2 + se_old^2) + 0.0005 (rounding), with se_old = se_new * sqrt(R_new / R_old).")
    ref = []
    for B, v2, v5 in ((15, -0.040, -0.138), (30, -0.012, -0.076), (60, 0.001, -0.031)):
        ref += [("rl1", f"diff|m5|B{B}|RS2", v2, 200, "draft 3.6, arl_v2.py"), ("rl1", f"diff|m5|B{B}|RS5", v5, 200, "draft 3.6, arl_v2.py")]
    for B, v in ((15, 0.006), (30, 0.000), (60, 0.003)):
        ref.append(("rl1", f"diff|m5|B{B}|SH3", v, 200, "draft 3.5, arl_v2.py (unstable sort on ties)"))
    for B, v in ((15, 0.002), (30, -0.003), (60, 0.000)):
        ref.append(("rl1", f"diff|m5|B{B}|SH3", v, 300, "draft 3.7, arl_alloc_v2.py"))
    for B, v in ((15, 0.007), (30, -0.000), (60, 0.002)):
        ref.append(("rl1", f"diff|m5|B{B}|SH3", v, 300, "metric_robustness.log"))
    for B, v in ((15, 0.847), (30, 0.880), (60, 0.899)):
        ref.append(("rl1", f"level|m5|B{B}|RS1", v, 300, "metric_robustness.log, RS1 level"))
    rep50 = {15: (0.79, -0.007, -0.031, -0.091, -0.289), 30: (0.81, 0.025, 0.020, -0.011, -0.097), 60: (0.82, 0.040, 0.048, 0.048, -0.006),
             120: (0.83, 0.045, 0.056, 0.073, 0.058), 240: (0.84, 0.039, 0.060, 0.079, 0.088)}
    for B, vals in rep50.items():
        ref.append(("rl2", f"level|m25|B{B}|n1", vals[0], 200, "arl_rep50.log, one-seed level (2 decimals)"))
        for n, v in zip((2, 3, 5, 10), vals[1:]):
            ref.append(("rl2", f"diff|m25|B{B}|n{n}", v, 200, "arl_rep50.log" + (" and draft 3.6" if B <= 60 and n in (2, 5) else "")))
    S["baseline_check"] = []
    for coll, key, old, r_old, src in ref:
        s = S[coll][key]; new = s["mean"][0]; r_new = R_RL1 if coll == "rl1" else R_RL2
        se_old = s["mc_se_mean"] * np.sqrt(r_new / r_old); tol = 2 * np.sqrt(s["mc_se_mean"] ** 2 + se_old ** 2) + (0.005 if "2 decimals" in src else 0.0005)
        flag = abs(new - old) > tol
        S["baseline_check"].append({"collection": coll, "quantity": key, "old": old, "new": new, "tolerance": float(tol), "differs": bool(flag), "source": src})
        log(f"    {coll} {key:22s} old {old:+.3f}  new {new:+.4f}  tolerance {tol:.4f}  {'DIFFERS' if flag else 'agrees'}   ({src})")
    # median and sign count of SH3 - RS1 from the existing arl_v2.json (read only)
    try:
        old = json.load(open(os.path.join(OUT, "arl_v2.json")))
        for B in BUDGETS1:
            d = np.array([old[n]["E"][f"B{B}_SH3"] - old[n]["E"][f"B{B}_RS1"] for n in per1]); s = S["rl1"][f"diff|m5|B{B}|SH3"]
            new = col(per1, f"diff|m5|B{B}|SH3")[0]
            S["baseline_check"].append({"collection": "rl1", "quantity": f"SH3-RS1 B{B} median / positive / per-landscape correlation", "old": [float(np.median(d)), int((d > 0).sum())], "new": [s["median"][0], s["n_pos"]], "corr": float(np.corrcoef(d, new)[0, 1]), "source": "arl_v2.json (R = 200)"})
            log(f"    rl1 SH3-RS1 budget {B}: arl_v2.json mean {d.mean():+.4f} median {np.median(d):+.4f} positive {(d > 0).sum()}/42 | here mean {s['mean'][0]:+.4f} median {s['median'][0]:+.4f} (MC se {s['mc_se_median']:.4f}) positive {s['n_pos']}/42 (MC sd {s['mc_sd_n_pos']:.1f}) | per-landscape correlation {np.corrcoef(d, new)[0, 1]:.3f}, largest per-landscape gap {np.abs(d - new).max():.3f}")
        alloc = json.load(open(os.path.join(OUT, "arl_alloc_v2.json"))); mrob = json.load(open(os.path.join(OUT, "metric_robustness.json")))
        for B in BUDGETS1:
            lv = {"arl_v2.json (R=200)": np.mean([old[n]["E"][f"B{B}_RS1"] for n in per1]), "arl_alloc_v2.json (R=300)": np.mean([alloc[n][f"{B}|RS1"] for n in per1]),
                  "metric_robustness.json (R=300)": np.mean([mrob[n][f"{B}|RS1|rank"] for n in per1])}
            sh = {"arl_v2.json (R=200)": np.mean([old[n]["E"][f"B{B}_SH3"] - old[n]["E"][f"B{B}_RS1"] for n in per1]), "arl_alloc_v2.json (R=300)": np.mean([alloc[n][f"{B}|SH3"] - alloc[n][f"{B}|RS1"] for n in per1]),
                  "metric_robustness.json (R=300)": np.mean([mrob[n][f"{B}|SH3|rank"] - mrob[n][f"{B}|RS1|rank"] for n in per1])}
            S["baseline_check"].append({"collection": "rl1", "quantity": f"B{B} RS1 level and SH3-RS1 in three existing runs", "old": {"level": {k: float(v) for k, v in lv.items()}, "sh3_minus_rs1": {k: float(v) for k, v in sh.items()}},
                                        "new": {"level": S["rl1"][f"level|m5|B{B}|RS1"]["mean"][0], "sh3_minus_rs1": S["rl1"][f"diff|m5|B{B}|SH3"]["mean"][0]}, "source": "existing JSON outputs, read only"})
            log(f"    rl1 budget {B}, unrounded: RS1 level here {S['rl1'][f'level|m5|B{B}|RS1']['mean'][0]:.4f} (MC se {S['rl1'][f'level|m5|B{B}|RS1']['mc_se_mean']:.4f}) vs " + ", ".join(f"{k} {v:.4f}" for k, v in lv.items()))
            log(f"                              SH3-RS1 here {S['rl1'][f'diff|m5|B{B}|SH3']['mean'][0]:+.4f} (MC se {S['rl1'][f'diff|m5|B{B}|SH3']['mc_se_mean']:.4f}) vs " + ", ".join(f"{k} {v:+.4f}" for k, v in sh.items()))
    except Exception as e:                                          # the comparison is optional; the analysis does not depend on it
        log(f"    (existing JSON outputs not compared: {e})")

    json.dump({"meta": {"seed": SEED, "R_rl2": R_RL2, "R_rl1": R_RL1, "n_boot": NBOOT, "truth_sizes_rl2": TRUTH2, "truth_sizes_rl1": TRUTH1,
                        "seconds": time.time() - t0, "numpy": np.__version__},
               "summary": S, "per_landscape": {"rl2": per2, "rl1": per1}}, open(os.path.join(OUT, "rev5_truth_noise.json"), "w"), indent=1)
    log(f"\ndone in {time.time() - t0:.0f} s")
