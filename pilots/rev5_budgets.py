"""Seeds per configuration at larger budgets, and every early-stopping cell.

Run from the repository root:  python -I pilots/rev5_budgets.py > pilots/out/rev5_budgets.log
Writes pilots/out/rev5_budgets.json. Reads, and does not modify, arl_v2.json, arl_alloc_v2.json, arl_rep50.json,
hporl_v3.json. Loaders are imported from arl_v2.py (RL-1) and arl_shrink_v2.py (RL-2; identical to arl_rep50.load,
but arl_rep50.py has no main guard, so importing it would rerun it and overwrite its output).

Part (a)  Random search with n seeds per configuration against one seed per configuration at a budget of B full
          runs, B in 15, 30, 60, 120, 240 and n in 1, 2, 3, 5, 10. Same definitions as arl_v2.py section D and
          arl_rep50.py section D: in each repetition the seeds are split at random into a selection half and a
          truth half (RL-1: 5 and 5; RL-2: 25 and 25); the strategy takes the first B // n configurations of one
          random order of the pool (every strategy uses a prefix of the same order), scores each by the mean final
          return of the first n selection seeds and keeps the best; the outcome is the percentile rank of that
          configuration's truth (mean of the truth half) among all configurations of the pool, (rank - 1)/(C - 1).
          RL-1 has 5 selection seeds, so n = 10 does not exist there.
Part (b)  "Stop every run at a fraction f of training, finish the winner": every cell saved in arl_v2.json
          (f = 0.5, 0.7; B = 15, 30, 60) and in arl_alloc_v2.json (FIX_1_f, f = 0.1 .. 0.8, plus the three-bracket
          mix), and a recomputation here with more repetitions so each cell has a Monte Carlo error.
Part (c)  Successive halving (one seed, reduction factor 3, rungs at 10%, 30%, 100%) minus one-seed random search
          on RL-1 and RL-3: mean, median, sign counts, from the saved outputs only.

Intervals: 95% percentile bootstrap of the across-landscape mean, environments resampled with replacement and all
landscapes of a drawn environment kept (the original interval). Monte Carlo error: standard error over repetitions
within a landscape, combined across landscapes as sqrt(sum se^2) / L. It measures the repetition count only.

The functions below are also imported by rev5_dependence.py and rev5_specification.py.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, sys, time, zlib
import numpy as np
from scipy.stats import rankdata, binomtest
sys.path.insert(0, "pilots")
import arl_v2
from rl2_files import rl2_files
from arl_shrink_v2 import load_rl2

T = 10
PER_SH = 0.1 + 0.2 / 3 + 0.7 / 9          # cost of one successive-halving start, in full runs
BUDGETS = (15, 30, 60, 120, 240)
NS = (1, 2, 3, 5, 10)
R_MAIN = 2000
SEED = 20261224


# ----------------------------------------------------------------------------------------------- data
def rl1_landscapes():
    """name -> array (configurations, seeds, checkpoints), floored as in arl_v2.load. Constant landscapes skipped."""
    out = {}
    for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
        Y = arl_v2.load(f)[0]
        if np.ptp(Y[:, :, -1]) < 1e-12:
            continue
        out[os.path.basename(f)[:-4]] = Y
    return out


def rl2_landscapes():
    """name -> array (configurations, seeds) of final returns, floored as in arl_shrink_v2.load_rl2."""
    out = {}
    for f in rl2_files():
        Y = load_rl2(f)
        if np.ptp(Y.mean(1)) < 1e-9:
            continue
        out[os.path.basename(f)[:-4]] = Y
    return out


def rl1_meta(name):
    return {"alg": name.rsplit("_", 1)[1], "env": name.rsplit("_", 1)[0], "domain": name.split("_")[0]}


def rl2_meta(name):
    env = name.split("_", 1)[1]
    return {"alg": name.split("_", 1)[0], "env": env, "domain": env.split("_")[0]}


def rng_for(name, salt=0):
    return np.random.default_rng([SEED, salt, zlib.crc32(name.encode())])


# ----------------------------------------------------------------------------------------------- kernel
class Draw:
    """R joint draws for one landscape: a seed permutation and a configuration order per repetition."""

    def __init__(self, rng, R, C, S):
        self.R, self.C, self.S = R, C, S
        self.perm = np.argsort(rng.random((R, S)), axis=1)
        self.order = np.argsort(rng.random((R, C)), axis=1)
        self.rows = np.arange(R)

    @classmethod
    def from_arrays(cls, perm, order):
        d = cls.__new__(cls); d.perm, d.order = np.asarray(perm), np.asarray(order)
        d.R, d.S, d.C = d.perm.shape[0], d.perm.shape[1], d.order.shape[1]; d.rows = np.arange(d.R)
        return d


def seed_mean(F, seeds):
    """F (C, S); seeds (R, n) -> (R, C): mean over the given seeds, per repetition (in chunks, to keep memory low)."""
    return np.concatenate([F[:, seeds[i:i + 250]].mean(2).T for i in range(0, seeds.shape[0], 250)])


def pct_rank(truth, method="average"):
    return (rankdata(truth, axis=1, method=method) - 1) / (truth.shape[1] - 1)


def pick_best(score, idx, tie="random"):
    """score (R, C); idx (R, k) candidates in drawing order. Ties go to the earliest in the (random) order, or with
    tie="first" to the lowest configuration index."""
    if tie == "first":
        idx = np.sort(idx, axis=1)
    s = np.take_along_axis(score, idx, 1)
    return idx[np.arange(idx.shape[0]), s.argmax(1)]


def keep_top(score, idx, m, tie="random"):
    if tie == "first":
        idx = np.sort(idx, axis=1)
    s = np.take_along_axis(score, idx, 1)
    return np.take_along_axis(idx, np.argsort(-s, axis=1, kind="stable")[:, :m], 1)


def sh_cost(rungs=(1, 3), eta=3):
    pts = list(rungs) + [T]; prev = 0; c = 0.0
    for j, r in enumerate(pts):
        c += (r - prev) / T / eta ** j; prev = r
    return c


def sh_pick(G, order, budget, rungs=(1, 3), eta=3, tie="random"):
    """G: {checkpoint (1-based): (R, C) one-seed scores}. Start int(budget / cost) configurations, keep the best
    1/eta at each rung, return the configuration with the best observed final score."""
    k0 = min(int(budget / sh_cost(rungs, eta)), order.shape[1]); idx = order[:, :k0]
    for r in rungs:
        idx = keep_top(G[r], idx, max(1, idx.shape[1] // eta), tie)
    return pick_best(G[T], idx, tie)


def sh_spend(budget, rungs=(1, 3), eta=3):
    """runs actually paid for (integer truncation at each rung)"""
    k = int(budget / sh_cost(rungs, eta)); pts = list(rungs) + [T]; prev = 0; c = 0.0; k0 = k
    for r in pts:
        c += k * (r - prev) / T; prev = r; k = max(1, k // eta)
    return k0, c


def spearman_rows(x, y):
    """row-wise Spearman of two (R, C) arrays; nan where either row is constant"""
    rx = rankdata(x, axis=1); ry = rankdata(y, axis=1)
    rx = rx - rx.mean(1, keepdims=True); ry = ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12, (rx * ry).sum(1) / den, np.nan)


def cluster_ci(v, clusters, stat=np.nanmean, nboot=4000, seed=5):
    """statistic, 2.5% and 97.5% bootstrap percentiles; clusters resampled with replacement"""
    v = np.asarray(v, float); clusters = np.asarray(clusters); labs = sorted(set(clusters.tolist()))
    members = [np.where(clusters == l)[0] for l in labs]; rng = np.random.default_rng(seed); b = np.empty(nboot)
    for i in range(nboot):
        b[i] = stat(v[np.concatenate([members[j] for j in rng.integers(0, len(labs), len(labs))])])
    return float(stat(v)), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def sign_summary(v):
    v = np.asarray(v, float); pos, neg = int((v > 0).sum()), int((v < 0).sum())
    p = float(binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else float("nan")
    return {"positive": pos, "negative": neg, "zero": int((v == 0).sum()), "n": int(v.size), "sign_test_p": p}


def fmt(t, d=3):
    return f"%+.{d}f [%+.{d}f, %+.{d}f]" % tuple(t)


# ----------------------------------------------------------------------------------------------- part (a)
def seeds_per_config(F, rng, R, draw=None):
    """F (C, S) final returns. Returns {(B, n): per-repetition percentile rank of the chosen configuration}."""
    C, S = F.shape; d = draw or Draw(rng, R, C, S); pr = pct_rank(seed_mean(F, d.perm[:, S // 2:])); out = {}
    for n in NS:
        if n > S // 2:
            continue
        M = seed_mean(F, d.perm[:, :n])
        for B in BUDGETS:
            k = B // n
            if 1 <= k <= C:
                out[(B, n)] = pr[d.rows, pick_best(M, d.order[:, :k])]
    return out


def summarise_seeds(per, envs, label, pool):
    """per: {landscape: {(B, n): array}}; returns table rows and prints them"""
    names = list(per); rows = []
    print(f"\n{label}: {len(names)} landscapes, {len(set(envs))} environments, pool {min(pool.values())} to {max(pool.values())} configurations, {R_MAIN} repetitions per landscape")
    print("  budget n | configs drawn (1 seed / n seeds) | runs spent (n seeds) | share of smallest pool drawn by 1 seed | level 1 seed | n minus 1: mean [95% CI env-clustered] | median | positive/negative of L | MC se of the mean | range of the mean when one environment is left out")
    for B in BUDGETS:
        base = np.array([per[l][(B, 1)].mean() for l in names])
        for n in NS[1:]:
            if (B, n) not in per[names[0]]:
                continue
            d = np.array([(per[l][(B, n)] - per[l][(B, 1)]).mean() for l in names])
            se = np.array([(per[l][(B, n)] - per[l][(B, 1)]).std(ddof=1) / np.sqrt(R_MAIN) for l in names])
            ci = cluster_ci(d, envs); s = sign_summary(d); share = B / min(pool.values()); ea = np.asarray(envs)
            loeo = {e: float(d[ea != e].mean()) for e in sorted(set(envs))}; lo_e = min(loeo, key=loeo.get); hi_e = max(loeo, key=loeo.get)
            row = {"budget": B, "seeds": n, "configs_1seed": B, "configs_nseed": B // n, "runs_spent_nseed": n * (B // n), "pool_min": min(pool.values()), "pool_max": max(pool.values()),
                   "share_of_smallest_pool_1seed": share, "censored": bool(share > 0.5), "level_1seed": float(base.mean()), "mean": ci[0], "lo": ci[1], "hi": ci[2],
                   "median": float(np.median(d)), **s, "mc_se_mean": float(np.sqrt((se ** 2).sum()) / len(d)), "leave_one_environment_out": {"min": loeo[lo_e], "without": lo_e, "max": loeo[hi_e], "max_without": hi_e},
                   "per_landscape": dict(zip(names, d.round(5).tolist()))}
            rows.append(row)
            print(f"  {B:4d} {n:2d} | {B:3d} / {B // n:3d} | {n * (B // n):3d} | {share:.2f}{' CENSORED' if share > 0.5 else ''} | {base.mean():.3f} | {fmt(ci)} | {np.median(d):+.3f} | {s['positive']}/{s['negative']} of {s['n']} (sign test p = {s['sign_test_p']:.3f}) | {row['mc_se_mean']:.4f} | leave one environment out: {loeo[lo_e]:+.3f} (without {lo_e}) to {loeo[hi_e]:+.3f}")
    return rows


def break_even(rows):
    out = {}
    for n in sorted({r["seeds"] for r in rows}):
        rr = sorted((r for r in rows if r["seeds"] == n), key=lambda r: r["budget"])
        first_pos = next((r["budget"] for r in rr if r["mean"] > 0), None)
        first_sig = next((r["budget"] for r in rr if r["lo"] > 0), None)
        last_sig_neg = max((r["budget"] for r in rr if r["hi"] < 0), default=None)
        cross = None
        for a, b in zip(rr[:-1], rr[1:]):
            if a["mean"] < 0 <= b["mean"]:      # zero crossing of the mean, linear in log budget
                cross = float(np.exp(np.log(a["budget"]) + (np.log(b["budget"]) - np.log(a["budget"])) * (0 - a["mean"]) / (b["mean"] - a["mean"])))
        out[n] = {"first_budget_mean_positive": first_pos, "interpolated_zero_crossing": cross, "first_budget_interval_above_zero": first_sig, "last_budget_interval_below_zero": last_sig_neg}
        print(f"  n = {n:2d}: mean difference first positive at budget {first_pos}; zero crossing interpolated in log budget at {('%.0f' % cross) if cross else 'n/a'}; interval first entirely above zero at {first_sig}; interval last entirely below zero at {last_sig_neg}")
    return out


def scale_ratio(F):
    """(95th percentile - median of the all-seed configuration means) over one seed's pooled within-configuration standard deviation"""
    m = F.mean(1); return float((np.percentile(m, 95) - np.median(m)) / (np.sqrt(F.var(1, ddof=1).mean()) + 1e-12))


def by_ratio(per, ratio, label):
    """exploratory, post hoc: two seeds minus one, landscapes split at a scale-to-noise ratio of 1"""
    from scipy.stats import spearmanr
    names = list(per); r = np.array([ratio[n] for n in names]); out = []
    print(f"  {label}: {int((r < 1).sum())} landscapes with a ratio below 1, {int((r >= 1).sum())} at or above 1")
    for B in BUDGETS:
        if (B, 2) not in per[names[0]]:
            continue
        d = np.array([(per[l][(B, 2)] - per[l][(B, 1)]).mean() for l in names]); rho = float(spearmanr(r, d)[0])
        o = {"budget": B, "mean_ratio_below_1": float(d[r < 1].mean()), "positive_below_1": int((d[r < 1] > 0).sum()), "n_below_1": int((r < 1).sum()), "mean_ratio_at_least_1": float(d[r >= 1].mean()),
             "positive_at_least_1": int((d[r >= 1] > 0).sum()), "n_at_least_1": int((r >= 1).sum()), "spearman_ratio_vs_difference": rho}
        out.append(o)
        print(f"    budget {B:3d}: ratio below 1: mean {o['mean_ratio_below_1']:+.3f}, positive in {o['positive_below_1']} of {o['n_below_1']} | ratio at least 1: mean {o['mean_ratio_at_least_1']:+.3f}, positive in {o['positive_at_least_1']} of {o['n_at_least_1']} | Spearman between ratio and difference {rho:+.2f}")
    return out


# ----------------------------------------------------------------------------------------------- part (b)
def early_stop_cells(Y, rng, R, budgets=(15, 30, 60), draw=None):
    """RL-1 landscape Y (C, S, T): per-repetition percentile rank for one-seed random search (RS1), successive
    halving (SH3) and "stop every run at checkpoint f, finish the winner" (stop f) for f = 1..9."""
    C, S, _ = Y.shape; d = draw or Draw(rng, R, C, S); pr = pct_rank(seed_mean(Y[:, :, -1], d.perm[:, S // 2:]))
    G = {t: Y[:, d.perm[:, 0], t - 1].T for t in range(1, T + 1)}; out = {}
    for B in budgets:
        out[(B, "RS1")] = pr[d.rows, pick_best(G[T], d.order[:, :B])]
        out[(B, "SH3")] = pr[d.rows, sh_pick(G, d.order, B)]
        for f in range(1, T):
            k = min(int((B - (1 - f / T)) / (f / T)), C)
            out[(B, f"stop{f}")] = pr[d.rows, pick_best(G[f], d.order[:, :k])]
    return out


def cell_summary(d, envs, se=None):
    ci = cluster_ci(d, envs); s = sign_summary(d)
    o = {"mean": ci[0], "lo": ci[1], "hi": ci[2], "median": float(np.median(d)), "min": float(np.min(d)), "max": float(np.max(d)), **s}
    if se is not None:
        o["mc_se_mean"] = float(np.sqrt((np.asarray(se) ** 2).sum()) / len(d))
    return o


def cell_line(lab, o):
    return f"  {lab:34s} {fmt((o['mean'], o['lo'], o['hi']))} | median {o['median']:+.3f} | range {o['min']:+.3f} to {o['max']:+.3f} | positive {o['positive']}, negative {o['negative']} of {o['n']} (sign test p = {o['sign_test_p']:.3f})" + (f" | MC se {o['mc_se_mean']:.4f}" if "mc_se_mean" in o else "")


if __name__ == "__main__":
    t0 = time.time(); res = {"settings": {"R": R_MAIN, "seed": SEED, "budgets": BUDGETS, "ns": NS, "bootstrap_resamples": 4000}}
    L1 = rl1_landscapes(); L2 = rl2_landscapes()
    env1 = [rl1_meta(n)["env"] for n in L1]; env2 = [rl2_meta(n)["env"] for n in L2]

    # ---------------- (a)
    print("PART (a): seeds per configuration, n seeds minus one seed, percentile rank of the chosen configuration")
    per1 = {n: seeds_per_config(Y[:, :, -1], rng_for(n, 1), R_MAIN) for n, Y in L1.items()}
    per2 = {n: seeds_per_config(Y, rng_for(n, 2), R_MAIN) for n, Y in L2.items()}
    rows1 = summarise_seeds(per1, env1, "RL-1 (ARLBench; selection 5 seeds, truth 5 seeds)", {n: Y.shape[0] for n, Y in L1.items()})
    print("  break-even on RL-1:"); be1 = break_even(rows1)
    rows2 = summarise_seeds(per2, env2, "RL-2 (Risk-aware ARLBench; selection 25 seeds, truth 25 seeds)", {n: Y.shape[0] for n, Y in L2.items()})
    print("  break-even on RL-2:"); be2 = break_even(rows2)
    print("  RL-2 pool sizes:", {n: Y.shape[0] for n, Y in L2.items() if Y.shape[0] < 512}, "(all others 512)")
    res["a"] = {"RL-1": rows1, "RL-2": rows2, "break_even": {"RL-1": be1, "RL-2": be2}}

    # RL-2 restricted to the landscapes with the full pool of 512, so the 240-run cells are not driven by the small pools
    full = [n for n in L2 if L2[n].shape[0] == 512]
    print(f"\n  RL-2, the {len(full)} landscapes with 512 configurations only (budget 240 draws 47% of the pool):")
    sub = []
    for B in BUDGETS:
        for n in NS[1:]:
            d = np.array([(per2[l][(B, n)] - per2[l][(B, 1)]).mean() for l in full]); ci = cluster_ci(d, [rl2_meta(l)["env"] for l in full]); s = sign_summary(d)
            sub.append({"budget": B, "seeds": n, "mean": ci[0], "lo": ci[1], "hi": ci[2], "median": float(np.median(d)), **s})
            print(f"  {B:4d} {n:2d} | {fmt(ci)} | median {np.median(d):+.3f} | {s['positive']}/{s['negative']} of {s['n']}")
    res["a"]["RL-2_full_pool_only"] = sub
    print("\n  Exploratory, chosen after seeing the tables above: two seeds minus one, by the landscape's ratio of (95th percentile - median of configuration means) to one seed's standard deviation")
    ratio1 = {n: scale_ratio(Y[:, :, -1]) for n, Y in L1.items()}; ratio2 = {n: scale_ratio(Y) for n, Y in L2.items()}
    res["a"]["exploratory_by_scale_ratio"] = {"RL-1": by_ratio(per1, ratio1, "RL-1"), "RL-2": by_ratio(per2, ratio2, "RL-2"), "ratio": {"RL-1": ratio1, "RL-2": ratio2}}

    # check against the rows that already exist in saved outputs
    saved2 = json.load(open("pilots/out/arl_rep50.json")); saved1 = json.load(open("pilots/out/arl_v2.json")); savedA = json.load(open("pilots/out/arl_alloc_v2.json"))
    # 1. exact replication: feed this script's kernel the random draws of the saved runs (same generator seed, same order of calls)
    g = np.random.default_rng(21); worst = 0.0
    for n, Y in L2.items():                      # arl_rep50.py: per repetition one seed permutation, then one configuration order
        pm, od = zip(*[(g.permutation(Y.shape[1]), g.permutation(Y.shape[0])) for _ in range(200)])
        o = seeds_per_config(Y, None, 200, Draw.from_arrays(pm, od))
        worst = max(worst, max(abs(o[(B, k)].mean() - saved2[n]["D"][f"B{B}_n{k}"]) for (B, k) in o))
    print(f"\n  Exact replication of arl_rep50.json section D (all {len(BUDGETS) * len(NS)} cells x {len(L2)} landscapes, including budgets 120 and 240) with its own random draws: largest absolute difference {worst:.2e}")
    res["replication"] = {"arl_rep50_D_max_abs_diff": worst}
    g = np.random.default_rng(11); worst_d = worst_e = worst_sh = 0.0; n_sh = 0
    for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):      # arl_v2.py analyses every file in this order
        n = os.path.basename(f)[:-4]; Y = arl_v2.load(f)[0]
        pm, od = zip(*[(g.permutation(Y.shape[1]), g.permutation(Y.shape[0])) for _ in range(200)]); dr = Draw.from_arrays(pm, od)
        o = seeds_per_config(Y[:, :, -1], None, 200, dr); e = early_stop_cells(Y, None, 200, draw=dr)
        worst_d = max(worst_d, max(abs(o[(B, k)].mean() - saved1[n]["D"][f"B{B}_n{k}"]) for B in (15, 30, 60) for k in (1, 2, 3, 5)))
        worst_e = max(worst_e, max(abs(e[(B, k)].mean() - saved1[n]["E"][f"B{B}_{k}"]) for B in (15, 30, 60) for k in ("RS1", "stop5", "stop7")))
        dsh = max(abs(e[(B, "SH3")].mean() - saved1[n]["E"][f"B{B}_SH3"]) for B in (15, 30, 60)); worst_sh = max(worst_sh, dsh); n_sh += dsh > 1e-9
    print(f"  Exact replication of arl_v2.json with its own random draws: section D largest absolute difference {worst_d:.2e}; section E RS1/stop5/stop7 {worst_e:.2e}; successive halving {worst_sh:.2e} "
          f"({n_sh} of 42 landscapes differ: arl_v2.py breaks ties at a rung with an unstable sort, this script with a stable one)")
    res["replication"].update({"arl_v2_D_max_abs_diff": worst_d, "arl_v2_E_fixed_max_abs_diff": worst_e, "arl_v2_E_SH3_max_abs_diff": worst_sh, "arl_v2_E_SH3_landscapes_differing": int(n_sh)})
    # 2. how far apart are independent 200-repetition runs? (30 runs with fresh random numbers, RL-2)
    spread = {}
    for srun in range(30):
        acc = {}
        for n, Y in L2.items():
            o = seeds_per_config(Y, rng_for(n, 100 + srun), 200)
            for (B, k) in o:
                if k > 1:
                    acc.setdefault((B, k), []).append((o[(B, k)] - o[(B, 1)]).mean())
        for c, v in acc.items():
            spread.setdefault(c, []).append(float(np.mean(v)))
    print("  Spread of the RL-2 across-landscape mean over 30 independent 200-repetition runs, and where the saved arl_rep50.json value falls:")
    res["a"]["mc_spread_200rep_runs"] = []
    for B in BUDGETS:
        line = []
        for k in NS[1:]:
            v = np.array(spread[(B, k)]); old = float(np.mean([saved2[l]["D"][f"B{B}_n{k}"] - saved2[l]["D"][f"B{B}_n1"] for l in L2])); z = (old - v.mean()) / v.std(ddof=1)
            res["a"]["mc_spread_200rep_runs"].append({"budget": B, "seeds": k, "saved": old, "mean_of_30_runs": float(v.mean()), "sd_of_30_runs": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max()), "z_of_saved": float(z)})
            line.append(f"n={k}: saved {old:+.3f}, runs {v.mean():+.3f} sd {v.std(ddof=1):.4f} (z {z:+.1f})")
        print(f"    budget {B:3d}: " + " | ".join(line))
    print("\n  Check against saved outputs (saved minus recomputed, across-landscape mean of the difference from one seed):")
    chk = []
    for B in BUDGETS:
        for n in NS[1:]:
            old = np.array([saved2[l]["D"][f"B{B}_n{n}"] - saved2[l]["D"][f"B{B}_n1"] for l in L2])
            new = np.array([(per2[l][(B, n)] - per2[l][(B, 1)]).mean() for l in L2])
            se_new = np.array([(per2[l][(B, n)] - per2[l][(B, 1)]).std(ddof=1) / np.sqrt(R_MAIN) for l in L2]); se_old = se_new * np.sqrt(R_MAIN / 200)
            z = (old - new) / np.sqrt(se_new ** 2 + se_old ** 2 + 1e-18); se_mean = float(np.sqrt((se_new ** 2 + se_old ** 2).sum()) / len(old))
            chk.append({"collection": "RL-2", "source": "arl_rep50.json (200 repetitions)", "budget": B, "seeds": n, "saved": float(old.mean()), "recomputed": float(new.mean()), "diff": float(old.mean() - new.mean()), "mc_se_of_diff": se_mean, "landscapes_beyond_2se": int((np.abs(z) > 2).sum())})
            print(f"    RL-2 arl_rep50.json  B={B:3d} n={n:2d}: saved {old.mean():+.3f}, recomputed {new.mean():+.3f}, difference {old.mean() - new.mean():+.4f} (MC se of the difference {se_mean:.4f}); landscapes beyond 2 se: {int((np.abs(z) > 2).sum())} of {len(old)}")
    for src, get, Rold in (("arl_v2.json (200 repetitions)", lambda l, B, n: saved1[l]["D"][f"B{B}_n{n}"] - saved1[l]["D"][f"B{B}_n1"], 200),
                           ("arl_alloc_v2.json (300 repetitions)", lambda l, B, n: savedA[l][f"{B}|RS{n}"] - savedA[l][f"{B}|RS1"], 300)):
        for B in (15, 30, 60):
            for n in (2, 3, 5):
                old = np.array([get(l, B, n) for l in L1]); new = np.array([(per1[l][(B, n)] - per1[l][(B, 1)]).mean() for l in L1])
                se_new = np.array([(per1[l][(B, n)] - per1[l][(B, 1)]).std(ddof=1) / np.sqrt(R_MAIN) for l in L1]); se_old = se_new * np.sqrt(R_MAIN / Rold)
                z = (old - new) / np.sqrt(se_new ** 2 + se_old ** 2 + 1e-18); se_mean = float(np.sqrt((se_new ** 2 + se_old ** 2).sum()) / len(old))
                chk.append({"collection": "RL-1", "source": src, "budget": B, "seeds": n, "saved": float(old.mean()), "recomputed": float(new.mean()), "diff": float(old.mean() - new.mean()), "mc_se_of_diff": se_mean, "landscapes_beyond_2se": int((np.abs(z) > 2).sum())})
                print(f"    RL-1 {src:36s} B={B:3d} n={n}: saved {old.mean():+.3f}, recomputed {new.mean():+.3f}, difference {old.mean() - new.mean():+.4f} (MC se {se_mean:.4f}); landscapes beyond 2 se: {int((np.abs(z) > 2).sum())} of {len(old)}")
    res["a"]["check_against_saved"] = chk
    print(f"  [part (a) done, {time.time() - t0:.0f} s]", flush=True)

    # ---------------- (b)
    print("\nPART (b): fixed-fidelity early stopping on RL-1, difference from one-seed random search in percentile rank")
    names1 = list(L1); resb = {"saved_arl_v2": {}, "saved_arl_alloc_v2": {}, "recomputed": {}}
    print(" Saved cells in arl_v2.json (200 repetitions; keys E.B<budget>_stop5, _stop7, _SH3, _RS1):")
    for B in (15, 30, 60):
        for k, lab in (("stop7", "stop at 70%, finish winner"), ("stop5", "stop at 50%, finish winner"), ("SH3", "successive halving")):
            d = np.array([saved1[n]["E"][f"B{B}_{k}"] - saved1[n]["E"][f"B{B}_RS1"] for n in names1]); o = cell_summary(d, env1)
            resb["saved_arl_v2"][f"B{B}_{k}"] = o; print(cell_line(f"budget {B} {lab}", o))
    print(" Saved cells in arl_alloc_v2.json (300 repetitions, a separate run; FIX_1_f = one seed, every run stopped at checkpoint f of 10, winner finished; HB = three-bracket mix):")
    for B in (15, 30, 60):
        for k in [f"FIX_1_{f}" for f in range(1, 9)] + ["SH3", "HB"]:
            if f"{B}|{k}" not in savedA[names1[0]]:
                print(f"  budget {B} {k}: not saved (it would draw more than the 256 configurations)"); continue
            d = np.array([savedA[n][f"{B}|{k}"] - savedA[n][f"{B}|RS1"] for n in names1]); o = cell_summary(d, env1)
            resb["saved_arl_alloc_v2"][f"B{B}_{k}"] = o; print(cell_line(f"budget {B} {k}", o))
    print(" Other fixed-fidelity cells saved in arl_alloc_v2.json (n seeds, stopped at checkpoint f), mean difference from one-seed random search:")
    for B in (15, 30, 60):
        for n in (2, 3, 5):
            vals = []
            for f in range(1, 9):
                key = f"{B}|FIX_{n}_{f}"
                if key in savedA[names1[0]]:
                    d = np.array([savedA[l][key] - savedA[l][f"{B}|RS1"] for l in names1]); resb["saved_arl_alloc_v2"][f"B{B}_FIX_{n}_{f}"] = cell_summary(d, env1); vals.append(f"f={f}: {d.mean():+.3f}")
            print(f"  budget {B}, {n} seeds: " + ", ".join(vals))
    print(f" Recomputed here ({R_MAIN} repetitions per landscape, independent random numbers):")
    es = {n: early_stop_cells(Y, rng_for(n, 3), R_MAIN) for n, Y in L1.items()}
    for B in (15, 30, 60):
        k0, spent = sh_spend(B)
        print(f"  budget {B}: successive halving starts {k0} of 256 configurations and pays for {spent:.1f} runs; stop-at-f draws " + ", ".join(f"f={f}: {min(int((B - (1 - f / T)) / (f / T)), 256)}" for f in range(1, T)))
        for k in ["SH3"] + [f"stop{f}" for f in range(1, T)]:
            d = np.array([(es[n][(B, k)] - es[n][(B, "RS1")]).mean() for n in names1]); se = [(es[n][(B, k)] - es[n][(B, "RS1")]).std(ddof=1) / np.sqrt(R_MAIN) for n in names1]
            o = cell_summary(d, env1, se); o["configs_drawn"] = k0 if k == "SH3" else min(int((B - (1 - int(k[4:]) / T)) / (int(k[4:]) / T)), 256)
            o["censored"] = bool(o["configs_drawn"] > 128); o["per_landscape"] = dict(zip(names1, d.round(5).tolist()))
            resb["recomputed"][f"B{B}_{k}"] = o; print(cell_line(f"budget {B} {k}" + (" CENSORED" if o["censored"] else ""), o))
    res["b"] = resb
    print(f"  [part (b) done, {time.time() - t0:.0f} s]", flush=True)

    # ---------------- (c)
    print("\nPART (c): successive halving (reduction factor 3; rungs 10%, 30%, 100%) minus one-seed random search, from saved outputs")
    resc = {}
    for src, get in (("RL-1 arl_v2.json (200 repetitions)", lambda n, B: saved1[n]["E"][f"B{B}_SH3"] - saved1[n]["E"][f"B{B}_RS1"]),
                     ("RL-1 arl_alloc_v2.json (300 repetitions)", lambda n, B: savedA[n][f"{B}|SH3"] - savedA[n][f"{B}|RS1"])):
        for B in (15, 30, 60):
            d = np.array([get(n, B) for n in names1]); o = cell_summary(d, env1); o["worst"] = names1[int(d.argmin())]; o["best"] = names1[int(d.argmax())]
            resc[f"{src}|B{B}"] = o; print(cell_line(f"{src[:22]} B={B}", o) + f" | lowest {o['worst']}, highest {o['best']}")
    h3 = json.load(open("pilots/out/hporl_v3.json"))
    for lab, keep in (("RL-3 all landscapes", lambda k: True), ("RL-3 PPO only", lambda k: k.startswith("PPO|")), ("RL-3 the 13 PPO environments of draft revision 4", lambda k: k in {"PPO|" + e for e in (
            "Acrobot-v1", "Alien-v0", "Ant-v2", "Asteroids-v0", "BankHeist-v0", "BeamRider-v0", "Bowling-v0", "Boxing-v0", "Breakout-v0", "CartPole-v1", "Enduro-v0", "Hopper-v2", "Humanoid-v2")})):
        for B in (15, 30, 60):
            ks = [k for k in h3 if keep(k) and B in h3[k]["budgets"]]
            if not ks:
                continue
            d = np.array([h3[k][f"SHmRS1_B{B}"] for k in ks]); se = np.array([h3[k][f"SHmRS1_B{B}_se"] for k in ks]); o = cell_summary(d, [k.split("|")[1] for k in ks], se)
            o["beyond_1.96_mc_se"] = {"positive": int((d > 1.96 * se).sum()), "negative": int((d < -1.96 * se).sum()), "neither": int((np.abs(d) <= 1.96 * se).sum())}
            o["landscapes"] = ks; o["start_share_of_pool_max"] = float(max(min(int(B / PER_SH), h3[k]["n_cfg"]) / h3[k]["n_cfg"] for k in ks))
            resc[f"{lab}|B{B}"] = o
            print(cell_line(f"{lab[:30]} B={B}", o) + f" | largest share of the pool started {o['start_share_of_pool_max']:.2f} | beyond 1.96 MC se: +{o['beyond_1.96_mc_se']['positive']} / -{o['beyond_1.96_mc_se']['negative']} / unclear {o['beyond_1.96_mc_se']['neither']}")
    res["c"] = resc
    json.dump(res, open("pilots/out/rev5_budgets.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"\ndone in {time.time() - t0:.0f} s")
