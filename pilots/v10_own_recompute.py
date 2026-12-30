"""Recomputation, from the raw public files, of every number in the abstract, in the list of claims of
Section 1 and in the worked example. Separate from the analysis
scripts: its own loader, floor rule, tie rule and search replay; it imports nothing from pilots/ or from the release.

    python -I pilots/v10_own_recompute.py PART SEED [DATA_DIR]      PART = A | B | C | D     SEED = 1, 2, 3, ...

writes pilots/out/v10_own_recompute_<PART>_s<SEED>.json. One process, numpy only. `pilots/v10_own_summary.py` puts
the seeds side by side.

A  scale of the data; inflation of the winner's search-time score at the six search sizes, in pooled seed SDs and in
   the winner's own standard error (ARLBench: every selection subset, 16 replicates of the random tie keys;
   Risk-Aware ARLBench: R_A random selection subsets per landscape); the formula of Section 3.2 from halves of the
   seeds; the worked example (search-time score, held-out mean and own standard error of the winner in return units).
B  Risk-Aware ARLBench, Section 4: error of the search-time score, the fresh-seed mean and the pooled mean against a
   30-seed held-out mean; coverage of t-intervals with and without selection.
C  Section 5: two tuned winners compared (equal searches; 16 configurations against 4).
D  Section 6: n seeds per configuration against one at 15 runs.

Rules, from the paper's text: final returns; missing or non-finite returns and returns below Q1 - 3 IQR of the
landscape's values (ARLBench: over all ten checkpoints) are set to that floor; scores are rounded to 1e-9 of the
landscape's range and ties are broken uniformly at random; the k configurations of a search are a uniformly random
subset (integrated out through rank weights in A, B and D; drawn in C).
"""
import csv, glob, json, math, os, sys, time
import numpy as np

PART = sys.argv[1]; SEED = int(sys.argv[2])
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = sys.argv[3] if len(sys.argv) > 3 else os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
if len(glob.glob(os.path.join(DATA, "arlbench", "landscapes", "*.csv"))) < 42 or len(glob.glob(os.path.join(DATA, "risk_arlbench", "dataset", "*.csv"))) < 22:
    raise SystemExit("ARLBench or Risk-Aware ARLBench is missing. Run: python data/fetch.py   (or set DATA_DIR)")
OUT = os.path.join(HERE, "out", f"v10_own_recompute_{PART}_s{SEED}.json")
SIX = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]
R_A = 150000; R_B = 20000; R_C = 100000; R_D = 8000
SCALE = float(os.environ.get("V10_SCALE", "1"))                 # V10_SCALE=0.02 is a quick test of the code path, not a reported run
if SCALE != 1: R_A, R_B, R_C, R_D = (max(int(x * SCALE), 400) for x in (R_A, R_B, R_C, R_D)); OUT = OUT.replace(".json", "_test.json")
T0 = time.time()


# ------------------------------------------------------------------------------------------------- data
def floor_rule(final, pool):
    """final: (C, S) with NaN where missing; pool: all values that define the floor."""
    v = pool[np.isfinite(pool)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(final), final, fl), fl)


def load_arlbench():
    """{name: (environment, algorithm, (256, 10) final returns)}; file <environment>_<algorithm>.csv."""
    out = {}
    for f in sorted(glob.glob(os.path.join(DATA, "arlbench", "landscapes", "*.csv"))):
        name = os.path.basename(f)[:-4]; env, alg = name.rsplit("_", 1); rows = []
        with open(f, newline="") as fh:
            rd = csv.DictReader(fh)
            for r in rd:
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


# ------------------------------------------------------------------------------------------------- pieces
def rank_weights(C, k):
    """w[j]: probability that the configuration at descending rank j of C is the best of a uniformly random k-subset."""
    w = np.zeros(C); w[0] = k / C
    for j in range(1, C - k + 1): w[j] = w[j - 1] * (C - j - k + 1) / (C - j)
    return w


def order_desc(score, rng, tol):
    """Row-wise descending order of score (M, C); scores equal after rounding to tol are ordered at random."""
    q = np.round(score / tol) if tol > 0 else score
    return np.lexsort((rng.random(q.shape), -q), axis=1)


def e_max(k):
    """Expected largest of k standard normal draws, by quadrature."""
    x = np.linspace(-10, 10, 200001); pdf = np.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    cdf = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    return float(np.trapezoid(x * k * pdf * cdf ** (k - 1), x))


def t_cdf(x, df):
    """Student's t distribution function for 2 and 4 degrees of freedom (closed forms)."""
    if df == 2: return 0.5 + x / (2 * math.sqrt(2 + x * x))
    if df == 4: u = x / math.sqrt(4 + x * x); return 0.5 + 0.75 * u - 0.25 * u ** 3
    raise ValueError(df)


def tcrit(df):
    """Two-sided 95% point of Student's t, by bisection on the closed-form distribution function."""
    lo, hi = 0.0, 100.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < 0.975: lo = mid
        else: hi = mid
    return (lo + hi) / 2


def pooled_sd(Y): return float(math.sqrt(Y.var(1, ddof=1).mean()))


def top_quarter_sd(Y):
    m = Y.mean(1); top = np.argsort(-m, kind="stable")[: Y.shape[0] // 4]; return float(math.sqrt(Y.var(1, ddof=1)[top].mean()))


def reliability(Y):
    C, S = Y.shape; msw = Y.var(1, ddof=1).mean(); msb = S * Y.mean(1).var(ddof=1); tau2 = max((msb - msw) / S, 0.0)
    return float(tau2 / (tau2 + msw)) if tau2 + msw > 0 else float("nan")


def batch_se(v, nb=20):
    b = np.array([x.mean() for x in np.array_split(np.asarray(v, float), nb)]); return float(b.std(ddof=1) / math.sqrt(nb))


# ------------------------------------------------------------------------------------------------- part A
def part_a():
    import itertools
    rl1, rl2 = load_arlbench(), load_risk(); res = {"settings": {"R_A": R_A, "seed": SEED}, "scale": {}, "landscapes": {}}
    for tag, D in (("ARLBench", rl1), ("Risk-Aware ARLBench", rl2)):
        res["scale"][tag] = {"landscapes": len(D), "runs": int(sum(Y.size for _, _, Y in D.values())), "environments": len({e for e, _, _ in D.values()}),
                             "configurations": sorted({Y.shape[0] for _, _, Y in D.values()}), "seeds": sorted({Y.shape[1] for _, _, Y in D.values()})}
    ek = {k: e_max(k) for k in (4, 8, 16)}; res["e_k"] = ek
    for tag, D in (("ARLBench", rl1), ("Risk-Aware ARLBench", rl2)):
        for li, (name, (env, alg, Y)) in enumerate(sorted(D.items())):
            rng = np.random.default_rng([2610, SEED, li, len(D)]); C, S = Y.shape; tol = 1e-9 * np.ptp(Y); tot = Y.sum(1); sd = pooled_sd(Y)
            W = {k: rank_weights(C, k) for k in (4, 8, 16)}; rec = {"dataset": tag, "env": env, "alg": alg, "C": C, "S": S, "pooled_sd": sd, "reliability": reliability(Y), "cells": {}}
            for n in (3, 5):
                if S == 10: subs = np.tile(np.array(list(itertools.combinations(range(S), n))), (16, 1))
                else: subs = None
                M = len(subs) if subs is not None else R_A; acc = {k: {a: [] for a in ("d", "se", "zero", "x", "t")} for k in W}
                for c0 in range(0, M, 2000):
                    sel = subs[c0:c0 + 2000] if subs is not None else np.argsort(rng.random((min(2000, M - c0), S)), 1)[:, :n]
                    Ys = Y[:, sel]; sx = Ys.sum(2); X = (sx / n).T; T = ((tot[:, None] - sx) / (S - n)).T; se = (Ys.std(2, ddof=1) / math.sqrt(n)).T
                    o = order_desc(X, rng, tol); g = lambda v: np.take_along_axis(v, o, 1)
                    Xo, To, so = g(X), g(T), g(se)
                    for k in W:
                        a = acc[k]; a["d"].append((Xo - To) @ W[k]); a["se"].append(so @ W[k]); a["zero"].append((so <= tol).astype(float) @ W[k]); a["x"].append(Xo @ W[k]); a["t"].append(To @ W[k])
                for k in W:
                    v = {a: np.concatenate(x) for a, x in acc[k].items()}; d, se = v["d"].mean(), v["se"].mean()
                    bd = np.array([x.mean() for x in np.array_split(v["d"], 16)]); bs = np.array([x.mean() for x in np.array_split(v["se"], 16)])
                    rec["cells"][f"k{k}_n{n}"] = {"inflation_raw": float(d), "inflation_raw_mcse": float(bd.std(ddof=1) / 4), "own_se_raw": float(se), "inflation_pooled_sd": float(d / sd),
                                                  "inflation_own_se": float(d / se) if se > 0 else float("inf"), "inflation_own_se_mcse": float((bd / bs).std(ddof=1) / 4) if se > 0 else float("nan"),
                                                  "zero_se_share": float(v["zero"].mean()), "search_time_score": float(v["x"].mean()), "held_out_mean": float(v["t"].mean()),
                                                  "held_out_mean_mcse": batch_se(v["t"], 16), "search_time_score_mcse": batch_se(v["x"], 16)}
            # formula of Section 3.2: inputs from one half of the seeds (ARLBench: all 252 halvings; Risk-Aware ARLBench: 300 random halvings)
            if S == 10: halves = [np.array(h) for h in itertools.combinations(range(S), 5)]
            else: halves = [rng.permutation(S)[: S // 2] for _ in range(300)]
            F = {key: [] for key in rec["cells"]}
            for h in halves:
                Z = Y[:, h]; N = Z.shape[1]; msw = Z.var(1, ddof=1).mean(); msb = N * Z.mean(1).var(ddof=1); tau2 = max((msb - msw) / N, 0.0)
                for k, n in SIX:
                    den = math.sqrt(tau2 + msw / n); F[f"k{k}_n{n}"].append(ek[k] * (msw / n) / den if den > 0 else float("nan"))
            for key, v in F.items(): rec["cells"][key]["formula_pooled_sd"] = float(np.nanmean(v) / sd)
            res["landscapes"][name] = rec
        print(tag, f"{time.time() - T0:.0f}s", flush=True)
    return res


# ------------------------------------------------------------------------------------------------- part B
def part_b():
    rl2 = load_risk(); res = {"settings": {"R_B": R_B, "seed": SEED, "search_side_seeds": 20, "held_out_seeds": 30}, "landscapes": {}}
    # exact normal data scored against a 30-seed held-out mean: P(|t_{n-1}| <= tcrit / sqrt(1 + n / 30))
    res["normal_baseline"] = {f"n{n}": 2 * t_cdf(tcrit(n - 1) / math.sqrt(1 + n / 30), n - 1) - 1 for n in (3, 5)}
    for li, (name, (env, alg, Y)) in enumerate(sorted(rl2.items())):
        rng = np.random.default_rng([2620, SEED, li]); C, S = Y.shape; tol = 1e-9 * np.ptp(Y); W = {k: rank_weights(C, k) for k in (4, 8, 16)}; acc = {}
        for c0 in range(0, R_B, 250):
            r = min(250, R_B - c0); perm = np.argsort(rng.random((r, S)), 1); Yp = Y[:, perm].transpose(1, 0, 2)      # (r, C, S): slots 0..19 search side, 20..49 held out
            T = Yp[:, :, 20:].mean(2)
            for n in (3, 5):
                A = Yp[:, :, :n]; x = A.mean(2); hw = tcrit(n - 1) * A.std(2, ddof=1) / math.sqrt(n)
                Fn = Yp[:, :, n:2 * n]; f = Fn.mean(2); hf = tcrit(n - 1) * Fn.std(2, ddof=1) / math.sqrt(n); f2 = Yp[:, :, n:2 * n + 2].mean(2); p = Yp[:, :, :2 * n].mean(2)
                vals = {"q_search": (x - T) ** 2, "q_fresh": (f - T) ** 2, "q_fresh_plus2": (f2 - T) ** 2, "q_pooled": (p - T) ** 2, "bias_search": x - T,
                        "cover_with": (np.abs(x - T) <= hw + tol).astype(float), "cover_without": (np.abs(f - T) <= hf + tol).astype(float)}
                o = order_desc(x, rng, tol)
                for a, v in vals.items():
                    vo = np.take_along_axis(v, o, 1)
                    for k in W: acc.setdefault((k, n, a), []).append(vo @ W[k])
        rec = {"env": env, "alg": alg, "pooled_sd": pooled_sd(Y), "cells": {}}
        for k, n in SIX:
            g = lambda a: np.concatenate(acc[(k, n, a)]); c = {}
            for a in ("search", "fresh", "fresh_plus2", "pooled"): c["rmse_" + a] = float(math.sqrt(g("q_" + a).mean()))
            bq = lambda a: np.sqrt(np.array([x.mean() for x in np.array_split(g("q_" + a), 20)]))
            c["fresh_minus_search"] = c["rmse_fresh"] - c["rmse_search"]; c["fresh_minus_search_mcse"] = float((bq("fresh") - bq("search")).std(ddof=1) / math.sqrt(20))
            c["bias_search"] = float(g("bias_search").mean()); c["cover_with"] = float(g("cover_with").mean()); c["cover_without"] = float(g("cover_without").mean())
            c["cover_without_mcse"] = batch_se(g("cover_without"))
            rec["cells"][f"k{k}_n{n}"] = c
        res["landscapes"][name] = rec; print(name, f"{time.time() - T0:.0f}s", flush=True)
    return res


# ------------------------------------------------------------------------------------------------- part C
def winners(Y, R, rng, npool, ns, chunk=4000):
    """Explicit searches on one landscape. Per repetition: one permutation of the seeds (first npool: search side, the
    rest: held out) and 16 configurations drawn without replacement; the search of size k uses the first k.
    Returns {(k, n): (x, f, t)}: winner's search-time score, fresh-seed mean (next n seeds) and held-out mean."""
    C, S = Y.shape; tol = 1e-9 * np.ptp(Y); out = {}
    for c0 in range(0, R, chunk):
        r = min(chunk, R - c0); perm = np.argsort(rng.random((r, S)), 1); cfg = np.argsort(rng.random((r, C)), 1)[:, :16]
        G = Y[cfg[:, :, None], perm[:, None, :]]                                   # (r, 16, S)
        t = G[:, :, npool:].mean(2)
        for n in ns:
            x = G[:, :, :n].mean(2); f = G[:, :, n:2 * n].mean(2) if 2 * n <= npool else np.full_like(x, np.nan)
            key = np.round(x / tol) + rng.random(x.shape) if tol > 0 else rng.random(x.shape)
            for k in (4, 8, 16):
                w = np.argmax(key[:, :k], 1); i = np.arange(r)
                out.setdefault((k, n), []).append(np.stack([x[i, w], f[i, w], t[i, w]]))
    return {key: np.concatenate(v, 1) for key, v in out.items()}


def part_c():
    res = {"settings": {"R_C": R_C, "seed": SEED}, "datasets": {}}
    for tag, D, npool, ns in (("Risk-Aware ARLBench", load_risk(), 20, (3, 5)), ("ARLBench", load_arlbench(), 6, (3,))):
        envs = {}
        for name, (env, alg, Y) in sorted(D.items()): envs.setdefault(env, []).append((alg, name, Y))
        pairs = {e: v for e, v in envs.items() if len(v) == 2}; out = {"search_side_seeds": npool, "environments": {}}
        for ei, (env, ((algA, nameA, YA), (algB, nameB, YB))) in enumerate(sorted(pairs.items())):
            rng = np.random.default_rng([2630, SEED, ei, npool]); WA = winners(YA, R_C, rng, npool, ns); WB = winners(YB, R_C, rng, npool, ns)
            tol = 1e-9 * max(np.ptp(YA), np.ptp(YB)); rec = {"A": nameA, "B": nameB, "cells": {}}

            def compare(a, b):
                """a, b: (3, R) winners of the two sides. Shares: reported ahead (ties one half), ahead on held-out seeds
                (ties one half), misordered by search-time scores and by fresh-seed means (reported tie one half)."""
                o = {}
                dt = a[2] - b[2]; st = np.where(np.abs(dt) <= tol, 0.0, np.sign(dt)); o["held_out_ahead"] = float(((st > 0) + 0.5 * (st == 0)).mean())
                for nm, row in (("search", 0), ("fresh", 1)):
                    d = a[row] - b[row]
                    if not np.isfinite(d).all(): continue
                    s = np.where(np.abs(d) <= tol, 0.0, np.sign(d)); o[nm + "_ahead"] = float(((s > 0) + 0.5 * (s == 0)).mean())
                    mis = np.where(s == 0, 0.5, np.where(st == 0, 0.5, (s != st).astype(float))); o[nm + "_misordered"] = float(mis.mean()); o[nm + "_misordered_mcse"] = batch_se(mis)
                    o[nm + "_tied"] = float((s == 0).mean())
                    if nm == "search": o["ahead_but_behind"] = float((((s > 0) + 0.5 * (s == 0)) * ((st < 0) + 0.5 * (st == 0))).mean())
                return o

            for n in ns:
                for k in (4, 8, 16): rec["cells"][f"equal_k{k}_n{n}"] = compare(WA[(k, n)], WB[(k, n)])
                rec["cells"][f"A16_B4_n{n}"] = compare(WA[(16, n)], WB[(4, n)]); rec["cells"][f"B16_A4_n{n}"] = compare(WB[(16, n)], WA[(4, n)])
            out["environments"][env] = rec; print(tag, env, f"{time.time() - T0:.0f}s", flush=True)
        res["datasets"][tag] = out
    return res


# ------------------------------------------------------------------------------------------------- part D
def part_d():
    res = {"settings": {"R_D": R_D, "seed": SEED, "budget": 15}, "landscapes": {}}
    for tag, D in (("ARLBench", load_arlbench()), ("Risk-Aware ARLBench", load_risk())):
        for li, (name, (env, alg, Y)) in enumerate(sorted(D.items())):
            rng = np.random.default_rng([2640, SEED, li, len(D)]); C, S = Y.shape; tol = 1e-9 * np.ptp(Y); h = S // 2; st = top_quarter_sd(Y); acc = {}
            for c0 in range(0, R_D, 200):
                r = min(200, R_D - c0); perm = np.argsort(rng.random((r, S)), 1); Yp = Y[:, perm].transpose(1, 0, 2); T = Yp[:, :, h:].mean(2)
                srt = np.sort(T, 1); lo = np.array([np.searchsorted(srt[i], T[i], "left") for i in range(r)]); hi = np.array([np.searchsorted(srt[i], T[i], "right") for i in range(r)])
                rk = (lo + hi - 1) / 2 / (C - 1)                                                        # average rank of tied values, as a percentile
                for n in (1, 2, 3, 5):
                    k = 15 // n; x = Yp[:, :, :n].mean(2); o = order_desc(x, rng, tol); w = rank_weights(C, k)
                    acc.setdefault(("rank", n), []).append(np.take_along_axis(rk, o, 1) @ w); acc.setdefault(("ret", n), []).append(np.take_along_axis(T, o, 1) @ w)
            rec = {"dataset": tag, "env": env, "top_quarter_sd": st}
            for n in (2, 3, 5):
                dr = np.concatenate(acc[("rank", n)]) - np.concatenate(acc[("rank", 1)]); dv = np.concatenate(acc[("ret", n)]) - np.concatenate(acc[("ret", 1)])
                rec[f"rank_cost_n{n}"] = float(dr.mean()); rec[f"rank_cost_n{n}_mcse"] = batch_se(dr); rec[f"return_cost_n{n}"] = float(dv.mean() / st) if st > 0 else float("nan")
            res["landscapes"][name] = rec
        print(tag, f"{time.time() - T0:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    res = {"A": part_a, "B": part_b, "C": part_c, "D": part_d}[PART]()
    res["seconds"] = round(time.time() - T0, 1); json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT, f"{time.time() - T0:.0f}s")
