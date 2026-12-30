"""A second, deliberately plain implementation of a few rev8 cells, to catch coding errors in rev8_common.

One repetition at a time, Python loops, scipy.stats.ttest_ind(equal_var=False) for the Welch test, its own draws of
configurations and seeds (rng.choice / rng.permutation), its own tie rule (round to 1e-9 of the range, rng.choice among
the tied). It shares with rev8_common only the data loader (rev6_common.load) and the definitions in the docstring of
rev8_common. It comes from the same project as the main implementation, so agreement is evidence against coding errors and
is not an independent replication.

Cells checked (RL-2, 20 non-truth and 30 truth seeds):
  pair     cc_cartpole, dqn (A) against ppo (B): 16 v 16 and 16 v 4 in both orientations, n = 3
  null     ppo_cc_acrobot against itself: 16 v 16 and 16 v 4, n = 3
  default  dqn_cc_cartpole, best of 16 on 3 against a default from the 70th to 80th percentile band

Run:  python -I pilots/rev8_check.py [R]
Writes pilots/out/rev8_check.json and .log; compares with pilots/out/rev8_{pairs,null,default}_rl2.json.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, math, sys, time
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6

R = int(sys.argv[1]) if len(sys.argv) > 1 else 40000
NPOOL = 20
OUT = "pilots/out/rev8_check"


def search(Y, cfgs, seeds, n, tol, rng):
    """Winner of the configurations cfgs on the first n of seeds; ties at random."""
    sc = [round(float(np.mean([Y[c, s] for s in seeds[:n]])) / tol) for c in cfgs]; best = max(sc)
    return int(rng.choice([c for c, v in zip(cfgs, sc) if v == best]))


def sign(d, tol, rng):
    return 1 if d > tol else (-1 if d < -tol else int(rng.choice([-1, 1])))


def welch_sig(x, y, tol):
    if np.var(x, ddof=1) / len(x) + np.var(y, ddof=1) / len(y) <= tol * tol: return abs(np.mean(x) - np.mean(y)) > tol
    return bool(stats.ttest_ind(x, y, equal_var=False).pvalue < 0.05)


def one(YA, YB, kA, kB, n, rng, same, default_band=None):
    """One repetition; returns a dict of scalars. same: the two searches are on one landscape (disjoint configurations,
    common truth seeds). default_band: B is a single configuration drawn from this index set (kB ignored)."""
    tol = 1e-9 * max(np.ptp(YA), np.ptp(YB)); S = YA.shape[1]
    pA = rng.permutation(S); ntA, trA = pA[:NPOOL], pA[NPOOL:]
    if same or default_band is not None: ntB, trB = ntA, trA
    else: pB = rng.permutation(S); ntB, trB = pB[:NPOOL], pB[NPOOL:]
    sA = rng.permutation(ntA); sB = rng.permutation(ntB)
    if default_band is not None:
        d = int(rng.choice(default_band)); cA = rng.choice(np.setdiff1d(np.arange(YA.shape[0]), [d]), kA, replace=False); wB = d
    elif same:
        c = rng.choice(YA.shape[0], kA + kB, replace=False); cA = c[:kA]; wB = search(YB, list(c[kA:]), sB, n, tol, rng)
    else:
        cA = rng.choice(YA.shape[0], kA, replace=False); wB = search(YB, list(rng.choice(YB.shape[0], kB, replace=False)), sB, n, tol, rng)
    wA = search(YA, list(cA), sA, n, tol, rng)
    xa, xb = YA[wA, sA[:n]], YB[wB, sB[:n]]; fa, fb = YA[wA, sA[n:2 * n]], YB[wB, sB[n:2 * n]]; ta, tb = YA[wA, trA].mean(), YB[wB, trB].mean()
    dt = ta - tb; dn = xa.mean() - xb.mean(); df = fa.mean() - fb.mean(); dp = (xa.mean() + fa.mean()) / 2 - (xb.mean() + fb.mean()) / 2
    sT = sign(dt, tol, rng); sn = sign(dn, tol, rng); sf = sign(df, tol, rng); sp = sign(dp, tol, rng); sig = welch_sig(xa, xb, tol); sigf = welch_sig(fa, fb, tol)
    return {"d_true": dt, "d_naive": dn, "gaperr_naive": dn - dt, "infl_a": xa.mean() - ta, "infl_b": xb.mean() - tb, "win_true": sT > 0, "win_naive": sn > 0,
            "flip_naive": sn != sT, "flip_fresh": sf != sT, "flip_pooled": sp != sT, "falsewin_naive": (sn > 0) and (sT < 0),
            "sig_naive": sig, "sigA_naive": sig and sn > 0, "sigwrong_naive": sig and sn != sT, "sig_fresh": sigf}


def run(label, YA, YB, kA, kB, n, seed, same=False, default_band=None):
    rng = np.random.default_rng(seed); acc = {}
    for _ in range(R):
        for a, v in one(YA, YB, kA, kB, n, rng, same, default_band).items(): acc.setdefault(a, []).append(float(v))
    return {a: [float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(R))] for a, v in acc.items()}


def main():
    log = c6.Log(OUT + ".log"); t0 = time.time(); L = {n: Y for n, e, Y in c6.load("RL-2")}
    main_ = {a: json.load(open(f"pilots/out/rev8_{a}_rl2.json")) for a in ("pairs", "null", "default")}
    A, B = L["dqn_cc_cartpole"], L["ppo_cc_cartpole"]; N = L["ppo_cc_acrobot"]; mu = A.mean(1)
    # the band of rev8_default: percentile ranks 0.70 to 0.80 of the all-seed means (ties there are ordered at random;
    # here by a stable sort, which can move a configuration at the band's edge)
    pr = np.empty(len(mu)); pr[np.argsort(mu, kind="stable")] = np.arange(len(mu)) / (len(mu) - 1); band = np.flatnonzero((pr >= 0.70) & (pr <= 0.80))
    jobs = [("pair AB|16|16|3", (A, B, 16, 16, 3, 901), {}, main_["pairs"]["pairs"]["cc_cartpole"]["cells"]["AB|16|16|3"]),
            ("pair AB|16|4|3", (A, B, 16, 4, 3, 902), {}, main_["pairs"]["pairs"]["cc_cartpole"]["cells"]["AB|16|4|3"]),
            ("pair BA|16|4|3", (B, A, 16, 4, 3, 903), {}, main_["pairs"]["pairs"]["cc_cartpole"]["cells"]["BA|16|4|3"]),
            ("null 16|16|3", (N, N, 16, 16, 3, 904), {"same": True}, main_["null"]["landscapes"]["ppo_cc_acrobot"]["cells"]["16|16|3"]),
            ("null 16|4|3", (N, N, 16, 4, 3, 905), {"same": True}, main_["null"]["landscapes"]["ppo_cc_acrobot"]["cells"]["16|4|3"]),
            ("default q75|16|3", (A, A, 16, 1, 3, 906), {"default_band": band}, main_["default"]["landscapes"]["dqn_cc_cartpole"]["cells"]["q75|16|3"])]
    res = {"R": R}; worst = 0.0
    for label, args, kw, ref in jobs:
        o = run(label, *args, **kw); res[label] = o; log(f"{label}   [{time.time() - t0:.0f}s]")
        for a, (m, se) in o.items():
            if a not in ref: continue
            z = (m - ref[a][0]) / math.hypot(se, ref[a][1]) if math.hypot(se, ref[a][1]) > 0 else 0.0; worst = max(worst, abs(z))
            log(f"    {a:16s} check {m:12.5g} ({se:.2g})   main {ref[a][0]:12.5g} ({ref[a][1]:.2g})   z = {z:+.2f}")
    log(f"largest |z| over {sum(len([a for a in res[j[0]] if a in j[3]]) for j in jobs)} comparisons: {worst:.2f}")
    res["worst_abs_z"] = worst; json.dump(res, open(OUT + ".json", "w"))


if __name__ == "__main__":
    main()
