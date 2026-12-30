"""RL-4 candidate: the Brax SAC sweep (google/brax, datasets/sac_5_million_steps.tar.gz, Apache-2.0).

Reads the JSON file extracted from that archive (data, never executed), verifies its structure, and runs the SAME statistics as
the paper's third collection by importing, unchanged:
  hporl_v3.analyse(Y, rng)   reliability, one-run rank agreement, inflation, successive halving, seeds per configuration
  arl_shrink_v2.run(...)     reporting estimators (naive, leave-one-seed-out, Tibshirani-Tibshirani, shrinkage)

Choices made BEFORE looking at any result (none was changed afterwards):
- Loader: one array per environment, [configurations, seeds, 41 evaluations], configurations sorted by hyperparameter
  tuple (the file itself is sorted by final reward, so file order is never used), seeds 0..4.
- Checkpoints: evaluation 0 is the untrained policy at 0 environment steps (identical for every configuration of a
  seed), so it is not a training checkpoint. The 40 evaluations after it are equally spaced; the 10 checkpoints are
  evaluations 4, 8, ..., 40 (0-based indices into the 41-point curve), i.e. hporl_v3's rule
  (arange(1, 11) * N) // 10 - 1 applied to the N = 40 post-initialisation evaluations. Checkpoint 1 is at 10.1% of
  the final step count and checkpoint 10 is the final evaluation.
  A second run with hporl_v3's rule applied to all 41 points (indices 3, 7, ..., 35, 40) is reported as a
  sensitivity check only.
- Preprocessing: hporl_v3.analyse applies the floor (first quartile minus three interquartile ranges) itself; for the
  reporting estimators the floor is computed on final returns only, exactly as arl_shrink_v2 does for RL-3.
- Seeds: 5 per configuration, so 3 selection seeds and 2 held-out truth seeds (analyse does this for S == 5).
- Random generators: one per environment, seeded from the environment name (hporl_v3's scheme). arl_shrink_v2.run
  draws from a module-level generator; it is replaced by a per-environment generator before each call.
- Intervals across environments: all 5^5 = 3,125 resamples of the five environments are enumerated (exact bootstrap,
  percentile 2.5 and 97.5). With five environments these intervals are rough and too narrow, so a Student-t interval
  for the mean (4 degrees of freedom) is printed next to each.

Usage:  python -I pilots/rl4_brax.py [path/to/sac_5_million_steps.json]
Writes pilots/out/rl4_brax.json and pilots/out/rl4_brax.log. Nothing else is written.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import sys
sys.dont_write_bytecode = True
import collections, contextlib, io, itertools, json, os, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
os.chdir(ROOT)                      # hporl_v3 and arl_shrink_v2 add the relative path "pilots" themselves
sys.path.insert(0, HERE)            # our own code directory only; never a data directory
import numpy as np
from scipy.stats import rankdata, t as student_t
import hporl_v3
import arl_shrink_v2

DATA = os.path.join(_paths.DATA, "brax/sac_5_million_steps.json")      # extract datasets/sac_5_million_steps.tar.gz of google/brax to $DATA_DIR/brax/
OUT_JSON = os.path.join(HERE, "out/rl4_brax.json"); OUT_LOG = os.path.join(HERE, "out/rl4_brax.log")
IDX = np.arange(1, 11) * 4                           # 4, 8, ..., 40
IDX_ALT = (np.arange(1, 11) * 41) // 10 - 1          # 3, 7, ..., 35, 40 (sensitivity only)
KS, NS = (4, 8, 16, 64), (2, 3)
ESTS = ("naive", "loso", "tt", "shrink", "shrink_top")
_log = []


def log(s=""):
    print(s, flush=True); _log.append(s)


def load_brax(path=DATA):
    """Returns (Y, info): Y[env] is a float array [configurations, seeds, evaluations] of evaluation returns
    (NaN where a run or a point is missing); info holds everything verified about the file."""
    recs = json.load(open(path))     # JSON only: parsed as data
    info = {"path": os.path.relpath(path, ROOT), "bytes": os.path.getsize(path), "n_records": len(recs)}
    info["record_keys"] = sorted({k for r in recs for k in r}); hp_keys = sorted({k for r in recs for k in r["hyperparams"]})
    levels = {k: sorted({r["hyperparams"][k] for r in recs}, key=lambda v: (str(type(v)), v)) for k in hp_keys}
    info["constant_fields"] = {k: v[0] for k, v in levels.items() if len(v) == 1}
    grid_keys = [k for k in hp_keys if len(levels[k]) > 1 and k not in ("env", "seed")]
    info["grid"] = {k: levels[k] for k in grid_keys}; info["grid_size"] = int(np.prod([len(levels[k]) for k in grid_keys]))
    envs = levels["env"]; seeds = levels["seed"]; info["envs"] = envs; info["seed_labels"] = seeds
    lens = collections.Counter(len(r["reward"]) for r in recs); info["curve_lengths"] = {str(k): v for k, v in sorted(lens.items())}
    info["wallclock_lengths"] = {str(k): v for k, v in sorted(collections.Counter(len(r["wallclock"]) for r in recs).items())}
    T = lens.most_common(1)[0][0]
    grids = collections.Counter(tuple(r["env_steps"]) for r in recs if len(r["env_steps"]) == T)
    steps = np.array(grids.most_common(1)[0][0]); info["n_distinct_step_grids_among_normal_runs"] = len(grids)
    info["env_steps"] = steps.tolist(); info["step_gaps"] = {str(int(g)): int(c) for g, c in zip(*np.unique(np.diff(steps), return_counts=True))}
    info["anomalies"] = []; Y = {}; info["per_env"] = {}
    keyc = collections.Counter((r["hyperparams"]["env"], tuple(r["hyperparams"][k] for k in grid_keys), r["hyperparams"]["seed"]) for r in recs)
    info["duplicate_env_config_seed_records"] = int(sum(c - 1 for c in keyc.values()))
    for e in envs:
        er = [r for r in recs if r["hyperparams"]["env"] == e]
        cfgs = sorted({tuple(r["hyperparams"][k] for k in grid_keys) for r in er}); ci = {c: i for i, c in enumerate(cfgs)}
        y = np.full((len(cfgs), len(seeds), T), np.nan); seen = np.zeros(y.shape[:2], int)
        for r in er:
            h = r["hyperparams"]; c = ci[tuple(h[k] for k in grid_keys)]; s = seeds.index(h["seed"]); st = list(r["env_steps"]); rw = list(r["reward"])
            if len(rw) == 2 * T and st[0::2] == st[1::2] and rw[0::2] == rw[1::2] and st[0::2] == steps.tolist():
                info["anomalies"].append({"env": e, "config": dict(zip(grid_keys, cfgs[c])), "seed": h["seed"],
                                          "what": f"curve stored twice ({len(rw)} points; every evaluation repeated with identical step and reward; the wallclock list interleaves two timelines); de-duplicated to {T} points"})
                rw = rw[0::2]; st = st[0::2]
            if len(rw) != T or st != steps.tolist():
                info["anomalies"].append({"env": e, "config": dict(zip(grid_keys, cfgs[c])), "seed": h["seed"], "what": f"unusable curve of length {len(rw)}; left as missing"}); continue
            y[c, s] = np.asarray(rw, float); seen[c, s] += 1
        fin = [r["reward"][-1] for r in er]
        info["per_env"][e] = {
            "n_records": len(er), "n_configs": len(cfgs), "full_grid": len(cfgs) == info["grid_size"] and set(cfgs) == set(itertools.product(*[levels[k] for k in grid_keys])),
            "seeds_per_config": {str(k): int(v) for k, v in sorted(collections.Counter(seen.sum(1).tolist()).items())},
            "n_missing_runs": int((seen == 0).sum()), "n_nonfinite_values": int((~np.isfinite(y)).sum()),
            "n_distinct_curves": len({tuple(c) for c in y.reshape(-1, T)}),
            "n_distinct_step0_returns": int(len(np.unique(y[:, :, 0]))), "n_distinct_step0_returns_per_seed": [int(len(np.unique(y[:, s, 0]))) for s in range(len(seeds))],
            "file_sorted_by_final_reward_descending": bool(np.all(np.diff(fin) <= 0)), "min": float(np.nanmin(y)), "max": float(np.nanmax(y))}
        Y[e] = y
    info["grid_keys"] = grid_keys
    info["file_env_order"] = [k for k, _ in itertools.groupby(r["hyperparams"]["env"] for r in recs)]
    return Y, info, {e: sorted({tuple(r["hyperparams"][k] for k in grid_keys) for r in recs if r["hyperparams"]["env"] == e}) for e in envs}


def floor_of(v):
    v = v[np.isfinite(v)]; q1, q3 = np.percentile(v, [25, 75]); return q1 - 3 * (q3 - q1)


def cc_(x, t):
    return float(np.corrcoef(rankdata(x), rankdata(t))[0, 1]) if np.ptp(x) > 1e-12 else float("nan")


def diagnostics(y, cfgs, grid_keys):
    """Descriptive only: divergence, grid regions, seed structure. Uses the raw 41-point curves."""
    C, S, T = y.shape; F = y[:, :, -1]; m = F.mean(1); init = y[:, :, 0]; peak = y.max(2); d = {}
    d["final_percentiles_0_5_25_50_75_95_100"] = np.percentile(F, [0, 5, 25, 50, 75, 95, 100]).tolist()
    d["untrained_return_per_seed"] = [float(np.median(init[:, s])) for s in range(S)]
    d["frac_runs_final_below_untrained"] = float((F < init).mean())
    d["frac_configs_mean_final_below_mean_untrained"] = float((m < init.mean(1)).mean())
    gain = peak - init
    d["frac_runs_lost_over_half_of_peak_gain_by_end"] = float(((peak - F) > 0.5 * gain)[gain > 0].mean())
    d["frac_runs_final_is_run_maximum"] = float((F >= peak).mean())
    Y10 = y[:, :, IDX]; fl = floor_of(Y10); d["floor_10ckpt"] = float(fl); d["frac_clipped_10ckpt"] = float((Y10 < fl).mean())
    flf = floor_of(F); d["floor_final"] = float(flf); d["frac_clipped_final"] = float((F < flf).mean())
    order = np.argsort(-m); q = C // 4; top, bot = order[:q], order[-q:]; tot = m.var(); reg = {}
    for j, k in enumerate(grid_keys):
        col = np.array([c[j] for c in cfgs]); lv = sorted(set(col.tolist())); lm = np.array([m[col == l].mean() for l in lv])
        reg[k] = {"levels": lv, "mean_final": lm.tolist(), "share_of_top_quarter": [float((col[top] == l).mean()) for l in lv],
                  "share_of_bottom_quarter": [float((col[bot] == l).mean()) for l in lv],
                  "eta2_main_effect": float(np.mean([(lm[lv.index(v)] - m.mean()) ** 2 for v in col.tolist()]) / (tot + 1e-12))}
    d["by_hyperparameter"] = reg
    d["seed_main_effect_share_of_within_config_SS"] = float(C * ((F.mean(0) - F.mean()) ** 2).sum() / (((F - m[:, None]) ** 2).sum() + 1e-12))
    rk = np.array([rankdata(F[:, s]) for s in range(S)]); cc = np.corrcoef(rk)
    d["mean_pairwise_seed_spearman_final"] = float(cc[np.triu_indices(S, 1)].mean())
    # one run's ranking at every evaluation against the mean final return of the other four seeds (descriptive; shows how fast early rankings change)
    d["one_run_rank_vs_other4_final_by_evaluation"] = [float(np.mean([cc_(y[:, s, t], np.delete(F, s, 1).mean(1)) for s in range(S)])) for t in range(T)]
    b = int(np.argmax(F[:, 0])); d["winner_on_seed0"] = {"score_seed0": float(F[b, 0]), "mean_other_seeds": float(F[b, 1:].mean())}
    return d


def boot(vals):
    """mean and median with exact percentile-bootstrap intervals over environments (all n^n resamples)."""
    v = np.asarray(vals, float); n = len(v); R = v[np.array(list(itertools.product(range(n), repeat=n)))]
    f = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    hw = float(student_t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n))      # t-interval for the mean: wider and more honest than the bootstrap at n = 5
    return {"mean": float(v.mean()), "mean_ci": f(R.mean(1)), "mean_t_ci": [float(v.mean() - hw), float(v.mean() + hw)], "median": float(np.median(v)), "median_ci": f(np.median(R, 1)),
            "min": float(v.min()), "max": float(v.max()), "n_pos": int((v > 0).sum()), "n": n}


KEYS = ("icc_all", "icc_topq", "icc_topq_crossfit", "rank_t1", "rank_t3", "rank_t5", "rank_t10", "obs_early_final",
        "infl_k8_n1", "infl_k8_n3", "infl_k16_n1", "infl_k16_n3", "infl_k64_n1", "infl_k64_n3",
        "RS1_B15", "RS1_B30", "RS1_B60", "SHmRS1_B15", "SHmRS1_B30", "SHmRS1_B60",
        "n2m1_B15", "n2m1_B30", "n2m1_B60", "n3m1_B15", "n3m1_B30", "n3m1_B60")


def fmt(b):
    return f"mean {b['mean']:+.3f} [{b['mean_ci'][0]:+.3f}, {b['mean_ci'][1]:+.3f}] (t-interval [{b['mean_t_ci'][0]:+.3f}, {b['mean_t_ci'][1]:+.3f}])  median {b['median']:+.3f} [{b['median_ci'][0]:+.3f}, {b['median_ci'][1]:+.3f}]  range {b['min']:+.3f} to {b['max']:+.3f}  positive in {b['n_pos']} of {b['n']}"


if __name__ == "__main__":
    t0 = time.time(); path = sys.argv[1] if len(sys.argv) > 1 else DATA
    Y, info, cfgs = load_brax(path); gk = info["grid_keys"]; envs = info["envs"]
    log(f"Brax SAC sweep: {info['path']} ({info['bytes']:,} bytes), {info['n_records']:,} records, keys {info['record_keys']}")
    log(f"environments ({len(envs)}): {envs}; order in file {info['file_env_order']}; seed labels {info['seed_labels']}")
    log(f"grid ({info['grid_size']} = " + " x ".join(str(len(v)) for v in info["grid"].values()) + "): " + "; ".join(f"{k} {v}" for k, v in info["grid"].items()))
    log(f"constant fields: {info['constant_fields']}")
    log(f"curve lengths (points: runs): {info['curve_lengths']}; wallclock list lengths: {info['wallclock_lengths']}; distinct step grids among normal runs: {info['n_distinct_step_grids_among_normal_runs']}")
    st = info["env_steps"]; log(f"evaluation steps: {st[0]}, {st[1]}, {st[2]}, ..., {st[-1]}; gaps (steps: count) {info['step_gaps']}; duplicate (env, config, seed) records: {info['duplicate_env_config_seed_records']}")
    for a in info["anomalies"]: log(f"ANOMALY {a['env']} seed {a['seed']} {a['config']}: {a['what']}")
    log(f"checkpoint indices used (0-based, into the 41-point curve): {IDX.tolist()} -> steps {[st[i] for i in IDX]} = {[round(st[i] / st[-1], 3) for i in IDX]} of the final step")
    log(f"sensitivity indices: {IDX_ALT.tolist()} -> {[round(st[i] / st[-1], 3) for i in IDX_ALT]} of the final step")
    for e in envs:
        p = info["per_env"][e]
        log(f"  {e:12s} records {p['n_records']} configs {p['n_configs']} full grid {p['full_grid']} seeds/config {p['seeds_per_config']} missing runs {p['n_missing_runs']} non-finite {p['n_nonfinite_values']} "
            f"distinct curves {p['n_distinct_curves']} distinct untrained returns {p['n_distinct_step0_returns']} (per seed {p['n_distinct_step0_returns_per_seed']}) sorted by final reward {p['file_sorted_by_final_reward_descending']} range [{p['min']:.2f}, {p['max']:.2f}]")
    res = {"meta": {"script": "pilots/rl4_brax.py", "analyse": "hporl_v3.analyse (imported unchanged)", "R_analyse": hporl_v3.R, "shrink": "arl_shrink_v2.run (imported unchanged)", "R_shrink": arl_shrink_v2.R,
                    "idx": IDX.tolist(), "idx_alt": IDX_ALT.tolist(), "seed_scheme": "default_rng([2028, crc32('BraxSAC|<env>')]) for analyse; [2029, crc32] for the sensitivity run; [67, crc32] for arl_shrink_v2.run",
                    "ks": KS, "ns": NS}, "structure": info, "per_env": {}, "alt_idx": {}, "shrink": {}, "diag": {}}
    log("\nDiagnostics (raw curves; descriptive)")
    for e in envs:
        d = diagnostics(Y[e], cfgs[e], gk); res["diag"][e] = d; pc = d["final_percentiles_0_5_25_50_75_95_100"]
        log(f"  {e:12s} final return min/5%/25%/50%/75%/95%/max " + "/".join(f"{x:.4g}" for x in pc) + f"; untrained per seed {[round(x, 2) for x in d['untrained_return_per_seed']]}")
        log(f"               runs ending below the untrained policy {d['frac_runs_final_below_untrained']:.3f}; configurations whose mean does {d['frac_configs_mean_final_below_mean_untrained']:.3f}; runs losing over half of their peak gain by the end {d['frac_runs_lost_over_half_of_peak_gain_by_end']:.3f}; "
            f"floor clips {d['frac_clipped_10ckpt']:.4f} of checkpoint values ({d['frac_clipped_final']:.4f} of finals); seed main effect / within-configuration SS {d['seed_main_effect_share_of_within_config_SS']:.3f}; "
            f"seed-to-seed Spearman {d['mean_pairwise_seed_spearman_final']:.2f}; winner on seed 0 scores {d['winner_on_seed0']['score_seed0']:.4g} there, {d['winner_on_seed0']['mean_other_seeds']:.4g} on the others")
        rc = d["one_run_rank_vs_other4_final_by_evaluation"]; log("               one-run rank agreement with the other four seeds' mean final, at evaluations 1,2,3,4,5,6,8,12,20,40: " + " ".join(f"{rc[t]:.2f}" for t in (1, 2, 3, 4, 5, 6, 8, 12, 20, 40)))
        for k, r in d["by_hyperparameter"].items():
            log(f"               {k:22s} eta2 {r['eta2_main_effect']:.2f} | " + " | ".join(f"{l}: mean {mm:.4g}, top-quarter share {a:.2f}, bottom-quarter share {b:.2f}" for l, mm, a, b in zip(r["levels"], r["mean_final"], r["share_of_top_quarter"], r["share_of_bottom_quarter"])))

    log(f"\nhporl_v3.analyse, {hporl_v3.R} repetitions per environment, 3 selection seeds and 2 held-out truth seeds")
    for e in envs:
        t1 = time.time(); crc = zlib.crc32(f"BraxSAC|{e}".encode())
        r = hporl_v3.analyse(Y[e][:, :, IDX].copy(), np.random.default_rng([2028, crc])); res["per_env"][e] = r
        log(f"  {e:12s} C={r['n_cfg']} S={r['n_seeds']} sel={r['n_sel']} ICC all {r['icc_all']:.3f} topq {r['icc_topq']:.3f}~{r['icc_topq_crossfit']:.3f} | rank@10% {r['rank_t1']:.3f} @30% {r['rank_t3']:.3f} @50% {r['rank_t5']:.3f} @100% {r['rank_t10']:.3f} obs {r['obs_early_final']:.3f} | "
            f"infl k8 {r['infl_k8_n1']:.3f}/{r['infl_k8_n3']:.3f} k16 {r['infl_k16_n1']:.3f}/{r['infl_k16_n3']:.3f} k64 {r['infl_k64_n1']:.3f}/{r['infl_k64_n3']:.3f} | SH-RS1 "
            + " ".join(f"B{b}:{r[f'SHmRS1_B{b}']:+.3f}±{1.96 * r[f'SHmRS1_B{b}_se']:.3f}" for b in r["budgets"]) + " | 2-1 " + " ".join(f"B{b}:{r[f'n2m1_B{b}']:+.3f}" for b in r["budgets"])
            + " | 3-1 " + " ".join(f"B{b}:{r[f'n3m1_B{b}']:+.3f}" for b in r["budgets"]) + f" | RS1 " + " ".join(f"B{b}:{r[f'RS1_B{b}']:.3f}" for b in r["budgets"]) + f" | {time.time() - t1:.0f}s")
    for e in envs:   # derived, Spearman-Brown: how much of the 2-seed truth mean's variance is configuration signal
        i = res["per_env"][e]["icc_all"]; res["per_env"][e]["truth_2seed_reliability_spearman_brown"] = float(2 * i / (1 + i))
    log("  reliability of the 2-seed truth mean (Spearman-Brown from ICC over all configurations): " + ", ".join(f"{e} {res['per_env'][e]['truth_2seed_reliability_spearman_brown']:.2f}" for e in envs))
    res["summary"] = {k: boot([res["per_env"][e][k] for e in envs]) for k in KEYS}
    log("\nAcross the 5 environments (exact bootstrap over environments; rough with n = 5)")
    for k in KEYS: log(f"  {k:18s} {fmt(res['summary'][k])}")
    for b in (15, 30, 60):
        k = f"SHmRS1_B{b}"; pos = [e for e in envs if res["per_env"][e][k] - 1.96 * res["per_env"][e][k + "_se"] > 0]; neg = [e for e in envs if res["per_env"][e][k] + 1.96 * res["per_env"][e][k + "_se"] < 0]
        res["summary"][k]["clearly_pos"] = pos; res["summary"][k]["clearly_neg"] = neg
        log(f"  budget {b}: successive halving beyond 1.96 Monte Carlo SE better in {pos}, worse in {neg}")

    log("\nEarly-stopping predictor (five pairs; too few for a correlation)")
    res["predictor_pairs"] = []
    for e in sorted(envs, key=lambda e: res["per_env"][e]["rank_t1"] / res["per_env"][e]["rank_t10"]):
        r = res["per_env"][e]; p = {"env": e, "rank_10pct": r["rank_t1"], "rank_end": r["rank_t10"], "ratio": r["rank_t1"] / r["rank_t10"], "obs_same_seed": r["obs_early_final"], "SH_minus_RS1_B15": r["SHmRS1_B15"], "se": r["SHmRS1_B15_se"]}
        res["predictor_pairs"].append(p); log(f"  {e:12s} ratio {p['ratio']:.3f} ({p['rank_10pct']:.3f} / {p['rank_end']:.3f}); same-seed 10%-vs-final {p['obs_same_seed']:.3f}; SH minus RS1 at 15: {p['SH_minus_RS1_B15']:+.3f} ± {1.96 * p['se']:.3f}")

    log(f"\narl_shrink_v2.run, {arl_shrink_v2.R} repetitions per environment, final returns, 3 selection seeds, truth = the 2 others; bias / RMSE in units of (95th percentile - median) of truth")
    for e in envs:
        F = Y[e][:, :, -1].copy(); fl = floor_of(F); F = np.maximum(np.where(np.isfinite(F), F, fl), fl); S = F.shape[1]; nsel = 3 if S < 10 else 5
        arl_shrink_v2.rng = np.random.default_rng([67, zlib.crc32(f"BraxSAC|{e}".encode())])
        res["shrink"][e] = arl_shrink_v2.run(F, nsel, slice(nsel, S), None, KS, NS); res["shrink"][e]["n_seeds"] = S
        log(f"  {e:12s} " + " | ".join(f"k{k} n{n}: " + " ".join(f"{x} {res['shrink'][e][f'{k}|{n}|{x}'][0]:+.2f}/{res['shrink'][e][f'{k}|{n}|{x}'][1]:.2f}" for x in ("naive", "loso", "tt", "shrink")) for k in (8, 64) for n in (3,)))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        arl_shrink_v2.table(res["shrink"], KS, NS, ESTS, "Brax SAC, arl_shrink_v2.table (truth from 2 seeds: RMSE includes truth noise, equal for every estimator)")
    log(buf.getvalue().rstrip())
    res["shrink_summary"] = {}
    for k in KS:
        for n in NS:
            row = {}
            for x in ESTS:
                b = [res["shrink"][e][f"{k}|{n}|{x}"][0] for e in envs]; rm = [res["shrink"][e][f"{k}|{n}|{x}"][1] for e in envs]
                row[x] = {"bias_median": float(np.median(b)), "bias_mean": float(np.mean(b)), "bias_min": float(min(b)), "bias_max": float(max(b)), "rmse_median": float(np.median(rm)), "rmse_mean": float(np.mean(rm)),
                          "n_rmse_below_naive": int(sum(res["shrink"][e][f"{k}|{n}|{x}"][1] < res["shrink"][e][f"{k}|{n}|naive"][1] for e in envs)),
                          "n_absbias_below_naive": int(sum(abs(res["shrink"][e][f"{k}|{n}|{x}"][0]) < abs(res["shrink"][e][f"{k}|{n}|naive"][0]) for e in envs))}
            row["cov_shrink_median"] = float(np.median([res["shrink"][e][f"cov|{k}|{n}|shrink"] for e in envs]))
            if n >= 3: row["cov_naive_t_median"] = float(np.median([res["shrink"][e][f"cov|{k}|{n}|naive"] for e in envs]))
            res["shrink_summary"][f"{k}|{n}"] = row
            log(f"  best of {k:2d}, {n} seeds (median over 5 environments, bias / RMSE, [bias range], (environments with RMSE below naive)): " + " | ".join(
                f"{x} {row[x]['bias_median']:+.2f}/{row[x]['rmse_median']:.2f} [{row[x]['bias_min']:+.2f},{row[x]['bias_max']:+.2f}]" + ("" if x == "naive" else f" ({row[x]['n_rmse_below_naive']})") for x in ESTS))

    log(f"\nSensitivity: checkpoints at indices {IDX_ALT.tolist()} (hporl_v3's rule on all 41 points, untrained evaluation counted)")
    for e in envs:
        r = hporl_v3.analyse(Y[e][:, :, IDX_ALT].copy(), np.random.default_rng([2029, zlib.crc32(f"BraxSAC|{e}".encode())])); res["alt_idx"][e] = r
        log(f"  {e:12s} rank@first {r['rank_t1']:.3f} @end {r['rank_t10']:.3f} | SH-RS1 " + " ".join(f"B{b}:{r[f'SHmRS1_B{b}']:+.3f}±{1.96 * r[f'SHmRS1_B{b}_se']:.3f}" for b in r["budgets"]) + f" | infl k64 {r['infl_k64_n1']:.3f}/{r['infl_k64_n3']:.3f} | 2-1 B15 {r['n2m1_B15']:+.3f}")
    res["alt_summary"] = {k: boot([res["alt_idx"][e][k] for e in envs]) for k in KEYS}
    for k in ("rank_t1", "rank_t10", "SHmRS1_B15", "SHmRS1_B30", "SHmRS1_B60", "infl_k64_n1", "n2m1_B15"): log(f"  {k:18s} {fmt(res['alt_summary'][k])}")
    log(f"\ntotal {time.time() - t0:.0f}s")
    json.dump(res, open(OUT_JSON, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    open(OUT_LOG, "w").write("\n".join(_log) + "\n")
