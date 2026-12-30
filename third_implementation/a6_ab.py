"""Separate check, statements (a) and (b): own explicit-loop re-derivation.
(a) top quarter (chosen on separate seeds) against the full pool: inflation in the winner's own standard errors (ratio
    of means E[d] / E[se]) and as a share of the ceiling e_k * s_pool / sqrt(n).
(b) RL-3 (cached arrays of hporl_v4.load_env; own floor rule and loops), RL-1 and RL-2: own standard errors.
usage: a6_ab.py a|b  [seed]
"""
import json, math, sys, time
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_load, a6_core as co

T0 = time.time(); what = sys.argv[1]; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
KS = (4, 8, 16); NB = 6


def searches(Y, rest, pool, n, R, rng, tol):
    """R searches: selection = n random seeds of `rest`, truth = the other seeds of `rest`; configurations: 16 drawn from
    `pool`, the first 4 / 8 / 16 used. returns {k: (d, se)} arrays of length R."""
    Cp = len(pool); S = len(rest); cf = pool[co.draw_cfgs(rng, R, Cp, 16)]; sp = rest[co.draw_seeds(rng, R, S)]
    G = Y[cf[:, :, None], sp[:, None, :]]                       # (R, 16, S)
    X = G[:, :, :n].mean(2); out = {}
    for k in KS:
        w = co.first_max(X[:, :k], tol); r = np.arange(R); g = G[r, w]
        x = g[:, :n].mean(1); t = g[:, n:].mean(1); se = g[:, :n].std(1, ddof=1) / math.sqrt(n)
        out[k] = (x - t, se)
    return out


def run_a(coll, nP, J, R, ns, seed, tag):
    L = a6_load.load(coll); res = []
    for li, (name, env, algo, Y) in enumerate(L):
        rng = np.random.default_rng([seed, 61, li]); C, S = Y.shape; tol = 1e-9 * np.ptp(Y); acc = {}
        for j in range(J):
            perm = rng.permutation(S); P, rest = perm[:nP], perm[nP:]
            order = rng.permutation(C); order = order[np.argsort(-Y[order][:, P].mean(1), kind="stable")]      # random order among ties
            for pname, pool in (("all", order), ("quarter", order[: C // 4])):
                sdp = math.sqrt(Y[pool][:, rest].var(1, ddof=1).mean())
                for n in ns:
                    o = searches(Y, rest, pool, n, R, rng, tol)
                    for k in KS:
                        d, se = o[k]; acc.setdefault((pname, k, n), []).append((d.mean(), se.mean(), sdp, (se <= tol).mean()))
        rec = {"name": name, "env": env}
        for key, v in acc.items():
            v = np.array(v); b = np.array_split(np.arange(J), NB)
            own = v[:, 0].mean() / v[:, 1].mean() if v[:, 1].mean() > 0 else float("inf")
            with np.errstate(divide="ignore", invalid="ignore"): r = np.where(v[:, 2] > 0, v[:, 0] / v[:, 2], np.nan)
            sc = float(np.nanmean(r)) * math.sqrt(key[2]) / co.emax(key[1])
            rec["%s|%d|%d" % key] = {"own": float(own), "share_ceiling": sc, "zero": float(v[:, 3].mean()), "d": float(v[:, 0].mean()),
                                     "own_b": [float(v[i, 0].mean() / v[i, 1].mean()) if v[i, 1].mean() > 0 else float("inf") for i in b],
                                     "sc_b": [float(np.nanmean(r[i])) * math.sqrt(key[2]) / co.emax(key[1]) for i in b]}
        res.append(rec); print(coll, name, "%.0fs" % (time.time() - T0), flush=True)
    json.dump(res, open(f"{a6_load.SCR}/a6_a_{tag}_s{seed}.json", "w"))


def floor_all(Y3):
    v = Y3[np.isfinite(Y3)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1); Z = Y3[:, :, -1]
    return np.maximum(np.where(np.isfinite(Z), Z, fl), fl)


def run_b(seed, R=60000):
    data = {"RL-1": [(n, e, Y) for n, e, a, Y in a6_load.load("RL-1")], "RL-2": [(n, e, Y) for n, e, a, Y in a6_load.load("RL-2")]}
    z = np.load(a6_load.ROOT + "/pilots/out/rev7_rl3_cache_main.npz")
    data["RL-3"] = [(k, k.split("|")[1], floor_all(z[k])) for k in sorted(z.files)]
    out = {}
    for coll, L in data.items():
        res = []
        for li, (name, env, Y) in enumerate(L):
            rng = np.random.default_rng([seed, 62, li, len(coll) + ord(coll[-1])]); C, S = Y.shape; tol = 1e-9 * np.ptp(Y); rec = {"name": name, "env": env, "C": C}
            allc = np.arange(C); alls = np.arange(S)
            for n in (3, 5):
                acc = {k: [] for k in KS}
                for c0 in range(0, R, 10000):
                    o = searches(Y, alls, allc, n, 10000, rng, tol)
                    for k in KS: acc[k].append(o[k])
                for k in KS:
                    d = np.concatenate([a[0] for a in acc[k]]); se = np.concatenate([a[1] for a in acc[k]]); bb = np.array_split(np.arange(R), NB)
                    rec[f"{k}|{n}"] = {"own": float(d.mean() / se.mean()) if se.mean() > 0 else float("inf"), "zero": float((se <= tol).mean()), "d": float(d.mean()),
                                       "own_b": [float(d[i].mean() / se[i].mean()) if se[i].mean() > 0 else float("inf") for i in bb], "meanratio_finite": float(np.mean(d[se > tol] / se[se > tol])) if (se > tol).any() else float("nan"),
                                       "sd_pool": float(math.sqrt(Y.var(1, ddof=1).mean()))}
            res.append(rec); print(coll, name, "%.0fs" % (time.time() - T0), flush=True)
        out[coll] = res
    json.dump(out, open(f"{a6_load.SCR}/a6_b_s{seed}.json", "w"))


if what == "a1": run_a("RL-1", 4, 24, 4000, (3,), SEED, "rl1")
elif what == "a2": run_a("RL-2", 10, 12, 4000, (3, 5), SEED, "rl2")
elif what == "a2x": run_a("RL-2", 25, 12, 4000, (3, 5), SEED, "rl2_p25")       # sensitivity: quarter chosen on 25 seeds (closer to "by true mean")
elif what == "b": run_b(SEED)
