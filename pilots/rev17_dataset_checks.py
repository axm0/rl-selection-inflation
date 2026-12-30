"""Two checks of the datasets, quoted in Appendices A and C.

ranges   Smallest and largest value of every searched hyperparameter in the files of ARLBench and Risk-Aware
         ARLBench (text on search spaces and the Risk-Aware ARLBench rows of Table A5).
copies   HPO-RL-Bench with the repeated configurations of nine DQN Atari landscapes merged. The files of the three
         exploration levels hold identical runs there; hporl_v4.py merges copies only where no run failed. Prints
         the counts, the reliability, the inflation, the formula and the seed-index test with the copies kept,
         merged, and without the nine landscapes.

Usage: python -I pilots/rev17_dataset_checks.py ranges|copies
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import collections, csv, glob, itertools, json, os, re, sys
from math import exp, lgamma, sqrt
import numpy as np
from scipy import integrate, stats

NINE = ["Asteroids", "BankHeist", "BeamRider", "Breakout", "Phoenix", "Pong", "Riverraid", "Seaquest", "SpaceInvaders"]
SIZES = [(k, n) for k in (4, 8, 16) for n in (3, 5)]


def ranges():
    _paths.need_data()
    csv.field_size_limit(10**9)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for path in sorted(glob.glob(f"{_paths.DATA}/arlbench/landscapes/*.csv")) + sorted(glob.glob(f"{_paths.DATA}/risk_arlbench/dataset/*.csv")):
        name = os.path.basename(path)[:-4]; risk = "risk_arlbench" in path
        alg, group = (name.split("_")[0], name.split("_")[1]) if risk else (name.split("_")[-1], name.split("_")[0])
        for row in csv.DictReader(open(path)):
            for col, v in row.items():
                if col.startswith("hp_config.") and v not in ("", None):
                    try:
                        x = float({"True": 1, "False": 0}.get(v, v))
                    except ValueError:
                        continue
                    if x == x:
                        r = groups[("Risk-Aware ARLBench" if risk else "ARLBench", alg, group)].setdefault(col[10:], [x, x])
                        r[0] = min(r[0], x); r[1] = max(r[1], x)
    for key in sorted(groups):
        print(" | ".join(key)); print("   " + "; ".join(f"{h} [{a:.4g}, {b:.4g}]" for h, (a, b) in sorted(groups[key].items())))


def kept_configurations(h, env, n):
    """The n configurations that hporl_v4.load_env keeps before it merges copies, in its order (sorted), read from the file names."""
    seeds = collections.defaultdict(set)
    for d in sorted(glob.glob(f"{h.ROOT}/DQN/{env}_[0-9]")):
        if not os.path.exists(d + "/.complete"): continue
        for root, _, files in os.walk(d):
            for f in files:
                m = h.NAME.match(f)
                if m and h.STATIC.match(m["body"]):
                    try:
                        json.load(open(os.path.join(root, f)))["returns_eval"]
                    except Exception:
                        continue  # the loader skips unreadable files too
                    seeds[(re.sub(r"_-?\d+(?:\.\d+)?", "", m["body"]), m["body"])].add(int(m["seed"]))
    for layout in sorted({k[0] for k in seeds}):
        cfgs = [k for k in seeds if k[0] == layout]; count = collections.Counter(s for k in cfgs for s in seeds[k])
        for share in (0.95, 0.70):
            shared = {s for s, c in count.items() if c >= share * len(cfgs)}
            keep = sorted(k for k in cfgs if shared <= seeds[k])
            if len(keep) == n:
                return [k[1] for k in keep]
    raise AssertionError(f"{env}: no set of configurations of size {n}")


def floor(Y):
    v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); f = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(Y), Y, f), f)


def components(Y):
    w = Y.var(1, ddof=1).mean(); return w, max(0.0, Y.mean(1).var(ddof=1) - w / Y.shape[1])


def inflation(Y, n):
    """Exact mean over all seed subsets and all sets of k configurations; ties share the win. {k: (excess, own SE)}"""
    C, S = Y.shape; tol = 1e-9 * (np.ptp(Y) or 1); total = Y.sum(1); acc = {k: np.zeros(2) for k in (4, 8, 16)}; m = 0
    cdf = {k: np.array([0.0 if j < k else exp(lgamma(j + 1) - lgamma(j - k + 1) - lgamma(C + 1) + lgamma(C - k + 1)) for j in range(C + 1)]) for k in acc}
    for s in itertools.combinations(range(S), n):
        Z = Y[:, s]; x = Z.mean(1); d = x - (total - x * n) / (S - n); se = Z.std(1, ddof=1) / sqrt(n)
        _, inv, cnt = np.unique(np.round((x - Y.min()) / tol), return_inverse=True, return_counts=True); hi = np.cumsum(cnt)
        for k in acc:
            p = ((cdf[k][hi] - cdf[k][hi - cnt]) / cnt)[inv]; acc[k] += [p @ d, p @ se]
        m += 1
    return {k: a / m for k, a in acc.items()}


def seed_share(Y, rng, B=2000):
    """Two-way analysis of variance: permutation p of the seed index and its share of the within-configuration variance."""
    C, S = Y.shape; R = Y - Y.mean(1, keepdims=True); total = (R**2).sum(); f = lambda A: C * (A.mean(0)**2).sum(); obs = f(R)
    p = (1 + sum(f(rng.permuted(R, axis=1)) >= obs * (1 - 1e-12) for _ in range(B))) / (B + 1)
    ms, me = obs / (S - 1), (total - obs) / ((C - 1) * (S - 1)); vs = max(0.0, (ms - me) / C)
    return p, vs / (vs + me)


def report(name, L):
    emax = {k: integrate.quad(lambda x: x * k * stats.norm.pdf(x) * stats.norm.cdf(x)**(k - 1), -10, 10)[0] for k in (4, 8, 16)}
    runs = sum(Y[:, :, -1].size for Y in L.values()); failed = sum(int(np.isnan(Y[:, :, -1]).sum()) for Y in L.values())
    print(f"{name}: {len(L)} landscapes, {min(map(len, L.values()))} to {max(map(len, L.values()))} configurations, {runs} runs, {failed} failed ({failed / runs:.1%})")
    F = {e: floor(Y)[:, :, -1] for e, Y in L.items()}; rel, pooled, own, ratio = [], [], [], []
    halves = {}
    for e, Y in F.items():
        w, t = components(Y); rel.append(t / (t + w)); halves[e] = [components(Y[:, h]) for h in itertools.combinations(range(Y.shape[1]), Y.shape[1] // 2)]
    for n in (3, 5):
        I = {e: inflation(Y, n) for e, Y in F.items()}
        for k in (4, 8, 16):
            sd = {e: sqrt(components(Y)[0]) for e, Y in F.items()}
            measured = np.median([I[e][k][0] / sd[e] for e in F]); own.append(np.nanmedian([I[e][k][0] / I[e][k][1] if I[e][k][1] > 0 else np.nan for e in F]))
            formula = np.median([np.mean([emax[k] * (a / n) / sqrt(b + a / n) if a > 0 else 0 for a, b in halves[e]]) / sd[e] for e in F])
            pooled.append((k, n, measured)); ratio.append(formula / measured)
    rng = np.random.default_rng(1700); A = np.array([seed_share(Y, rng) for Y in F.values()])
    print(f"   reliability {np.median(rel):.3f}; inflation {min(own):.2f} to {max(own):.2f} own standard errors, {dict(((k, n), round(v, 3)) for k, n, v in pooled)[(16, 3)]:.2f} pooled seed SDs at best of 16 on 3 seeds;"
          f" formula over measured {min(ratio):.3f} to {max(ratio):.3f}; seed index p < 0.05 in {(A[:, 0] < .05).sum()}, median share {np.median(A[:, 1]):.2%}")


def copies():
    _paths.need_hporl()
    sys.path.insert(0, "pilots"); import hporl_v4 as h
    as_loaded, merged = {}, {}
    for alg in ("PPO", "DQN", "SAC"):
        for env in sorted({os.path.basename(d)[:-2] for d in glob.glob(f"{h.ROOT}/{alg}/*_[0-9]")}):
            Y, note = h.load_env(alg, env)
            if Y is None: continue
            as_loaded[f"{alg}|{env}"] = merged[f"{alg}|{env}"] = Y
            if alg == "DQN" and env[:-3] in NINE:
                group = collections.defaultdict(list); i = 0
                for body in kept_configurations(h, env, len(Y) + int(re.search(r"duplicates_removed=(\d+)", note)[1])):
                    g = group[re.sub(r"_epsilon_[\d.]+", "", body)]
                    if g and np.isfinite(Y[g[0]]).all(): continue  # a copy without failed runs, already merged by the loader
                    g.append(i); i += 1
                assert i == len(Y), env
                assert all(np.array_equal(Y[g[0]], Y[j], equal_nan=True) for g in group.values() for j in g), env
                merged[f"{alg}|{env}"] = Y[[g[0] for g in group.values()]]; assert len(group) == 36
    report("as loaded", as_loaded); report("copies merged", merged)
    report("without the nine", {e: Y for e, Y in as_loaded.items() if not (e.startswith("DQN") and e[4:-3] in NINE)})


if __name__ == "__main__":
    {"ranges": ranges, "copies": copies}[sys.argv[1]]()
