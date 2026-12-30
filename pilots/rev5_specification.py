"""A specification table. Headline RL-1 and RL-2 quantities under one alternative
analysis choice at a time.

Run from the repository root:  python -I pilots/rev5_specification.py > pilots/out/rev5_specification.log
Writes pilots/out/rev5_specification.json. Imports the kernel from rev5_budgets.py; reads the raw files itself
(the existing loaders apply the default floor, so alternatives to it need the unfloored values) and asserts that
its default reproduces arl_v2.load and arl_shrink_v2.load_rl2 exactly. Modifies nothing.

Headlines (per landscape, then summarised over landscapes with a 95% bootstrap interval, environments resampled):
  rel_all         share of one run's variance due to the configuration, all configurations (one-way ICC)   median
  rel_topq_same   the same among the top quarter chosen by the mean over all seeds                          median
  rel_topq_cross  the same, quarter chosen on a separate subset of seeds (RL-1: 4 of 10; RL-2: 20 of 50)     median
  rank1           Spearman between one seed's final scores and the held-out truth                           median
  infl64_n1, n3   best of 64 on 1 or 3 seeds: winner's selection mean minus its truth, over the scale unit   median
  sh_15           successive halving minus one-seed random search at 15 full runs (RL-1 only)                mean
  n2_15           two seeds per configuration minus one, at 15 full runs                                     mean
Default choices are those of arl_v2.py / arl_rep50.py / reliability_curve.py / topq_crossfit.py: floor at
Q1 - 3 IQR with clipping and missing runs set to the floor; half the seeds for selection and half for truth;
scale unit = 95th percentile minus median of the truth, per repetition; percentile rank with average ranks for
ties; selection ties to the first in the random drawing order; final score = last checkpoint.
Every specification uses the same random draws (same generator seed per landscape), so differences between a
default and an alternative are paired and are not Monte Carlo noise.

Flags in the table, fixed before any alternative was run:
  conclusion  rel_all "above 0.5"; rel_topq_* "below 0.5"; rank1 "above 0.5"; infl64_* "interval above zero";
              sh_15 "interval includes zero"; n2_15 "interval below zero" on RL-1 and "interval includes zero" on
              RL-2 (the original readings). A cell is marked CHANGES when the reading is true under the default and
              false under the alternative, or the reverse.
  moved       the alternative's point estimate lies outside the default's 95% interval (not applied when the
              alternative changes the unit of the quantity).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "pilots")
import arl_v2
import rev5_budgets as rb
from rev5_budgets import Draw, seed_mean, pct_rank, pick_best, sh_pick, spearman_rows, cluster_ci, T
from rl2_files import rl2_files
from arl_shrink_v2 import load_rl2, num

R = 1000              # repetitions per landscape and specification
NSPLIT = 100          # seed splits for the cross-fitted top quarter
NBOOT = 2000
HEAD = ["rel_all", "rel_topq_same", "rel_topq_cross", "rank1", "infl64_n1", "infl64_n3", "sh_15", "n2_15"]
STATNAME = {h: ("mean" if h in ("sh_15", "n2_15") else "median") for h in HEAD}
STAT = {"mean": np.nanmean, "median": np.nanmedian}
DEFAULT = {"floor": "q1_3iqr", "scale": "p95_med", "scale_source": "truth", "tie": "random", "rank_ties": "average", "truth": "half", "score": "rank", "equal_spend": False,
           "rungs": (1, 3), "eta": 3, "final": "last", "topq": (1, 4), "topq_by": "mean", "np_scale": 1.0, "scale_guard": "add_1e-12"}
DRAFT = {"RL-1": {"rel_all": (0.74, None), "rel_topq_same": (0.33, None), "rel_topq_cross": (0.38, 20), "rank1": (0.77, 40), "infl64_n1": (0.39, 200), "infl64_n3": (0.17, 200), "sh_15": (0.006, 200), "n2_15": (-0.040, 200)},
         "RL-2": {"rel_all": (0.54, None), "rel_topq_same": (0.21, None), "rel_topq_cross": (0.24, 20), "rank1": (0.76, 40), "infl64_n1": (0.75, 200), "infl64_n3": (0.36, 200), "n2_15": (-0.007, 200)}}
READING = {"rel_all": ("above 0.5", lambda p, lo, hi: p > 0.5), "rel_topq_same": ("below 0.5", lambda p, lo, hi: p < 0.5), "rel_topq_cross": ("below 0.5", lambda p, lo, hi: p < 0.5),
           "rank1": ("above 0.5", lambda p, lo, hi: p > 0.5), "infl64_n1": ("interval above zero", lambda p, lo, hi: lo > 0), "infl64_n3": ("interval above zero", lambda p, lo, hi: lo > 0),
           "sh_15": ("interval includes zero", lambda p, lo, hi: lo <= 0 <= hi), "n2_15|RL-1": ("interval below zero", lambda p, lo, hi: hi < 0), "n2_15|RL-2": ("interval includes zero", lambda p, lo, hi: lo <= 0 <= hi)}
# (label of the choice, default, alternative, overrides, which blocks to recompute, collections, changes the unit of these headlines)
SPECS = [
    ("floor for failed runs", "Q1 - 3 IQR, clip and fill", "Q1 - 1.5 IQR, clip and fill", {"floor": "q1_1.5iqr"}, "both", ("RL-1", "RL-2"), ()),
    ("floor for failed runs", "Q1 - 3 IQR, clip and fill", "none: no clipping; missing runs at Q1 - 3 IQR", {"floor": "noclip_missing_q1_3iqr"}, "both", ("RL-1", "RL-2"), ()),
    ("floor for failed runs", "Q1 - 3 IQR, clip and fill", "minimum finite value: no clipping; missing runs at the minimum", {"floor": "min_finite"}, "both", ("RL-1", "RL-2"), ()),
    ("scale unit", "95th percentile - median of truth", "90th percentile - median", {"scale": "p90_med"}, "search", ("RL-1", "RL-2"), ("infl64_n1", "infl64_n3")),
    ("scale unit", "95th percentile - median of truth", "interquartile range of truth", {"scale": "iqr"}, "search", ("RL-1", "RL-2"), ("infl64_n1", "infl64_n3")),
    ("scale unit", "95th percentile - median of truth", "one seed's standard deviation (pooled within configuration, truth seeds)", {"scale": "seed_sd"}, "search", ("RL-1", "RL-2"), ("infl64_n1", "infl64_n3")),
    ("where the scale is computed", "truth seeds, per repetition", "means over all seeds, once", {"scale_source": "all_seeds"}, "search", ("RL-1", "RL-2"), ()),
    ("repetitions where the scale is zero", "kept (1e-12 added to the scale)", "dropped (scale below 1e-9), as reliability_curve.py does", {"scale_guard": "drop"}, "search", ("RL-1", "RL-2"), ()),
    ("ties among candidates", "random (first in the random order)", "first (lowest configuration index)", {"tie": "first"}, "both", ("RL-1", "RL-2"), ()),
    ("ties in the truth ranking", "average rank", "strict (share of configurations strictly worse)", {"rank_ties": "min"}, "search", ("RL-1", "RL-2"), ()),
    ("top quarter", "best quarter by mean", "best third by mean", {"topq": (1, 3)}, "rel", ("RL-1", "RL-2"), ()),
    ("top quarter", "best quarter by mean", "best fifth by mean", {"topq": (1, 5)}, "rel", ("RL-1", "RL-2"), ()),
    ("top quarter", "best quarter by mean", "best quarter by median over seeds", {"topq_by": "median"}, "rel", ("RL-1", "RL-2"), ()),
    ("seeds used to choose the cross-fitted quarter", "4 of 10 (RL-1), 20 of 50 (RL-2)", "half as many: 2 and 10", {"np_scale": 0.5}, "rel", ("RL-1", "RL-2"), ()),
    ("truth seeds", "half: 5 (RL-1), 25 (RL-2)", "2", {"truth": 2}, "search", ("RL-1", "RL-2"), ()),
    ("truth seeds", "half: 5 (RL-1), 25 (RL-2)", "3 (RL-1), 5 (RL-2)", {"truth": {"RL-1": 3, "RL-2": 5}}, "search", ("RL-1", "RL-2"), ()),
    ("truth seeds", "half: 5 (RL-1), 25 (RL-2)", "every seed not used for selection in that comparison (RL-1: 9, 8 or 7; RL-2: 49, 48 or 47)", {"truth": "all_unused"}, "search", ("RL-1", "RL-2"), ()),
    ("final score", "last checkpoint", "mean of the last two checkpoints", {"final": "mean_last2"}, "both", ("RL-1",), ()),
    ("score of the chosen configuration", "percentile rank", "truth scaled by (95th percentile - median), clipped to [-1, 1.5]", {"score": "norm"}, "search", ("RL-1", "RL-2"), ("sh_15", "n2_15")),
    ("score of the chosen configuration", "percentile rank", "1 if among the best tenth", {"score": "top10"}, "search", ("RL-1", "RL-2"), ("sh_15", "n2_15")),
    ("budget actually spent", "nominal 15 (successive halving pays 14.3, two seeds pay 14)", "one-seed random search limited to 14 runs", {"equal_spend": True}, "search", ("RL-1", "RL-2"), ()),
    ("successive-halving design", "reduction factor 3, rungs 10% and 30%", "reduction factor 2, rungs 10%, 20%, 40%, 80%", {"rungs": (1, 2, 4, 8), "eta": 2}, "search", ("RL-1",), ()),
    ("successive-halving design", "reduction factor 3, rungs 10% and 30%", "reduction factor 3, one rung at 30%", {"rungs": (3,), "eta": 3}, "search", ("RL-1",), ()),
]
NOT_VARIED = [
    ("missing runs dropped instead of set to the floor", "a search has to give a failed run some value, and dropping needs unbalanced estimators through the whole pipeline; six RL-1 landscapes have 2% to 18% missing runs, RL-2 has none; the 'minimum finite value' row is the harshest fill and 'none' the mildest"),
    ("RL-2 de-duplication (19 files, not 20)", "not discretionary: the dropped file is byte-identical to one that is kept"),
    ("selection/truth split other than the number of truth seeds", "covered by the truth-seed rows; RL-1 has 10 seeds, so more selection seeds means fewer truth seeds"),
    ("every RL-3 choice (static configurations, alignment at the shortest common length, 20-evaluation minimum, 95% then 70% shared-seed rule, 4 seeds and 100 configurations, file layout, ragged-length skip, completed downloads only)", "RL-3 is still downloading and each alternative needs the raw run files re-read (minutes per environment); the task was limited to RL-1 and RL-2"),
    ("final score as the mean of the last 10% of evaluations", "only RL-3 has 100 evaluations; on RL-1 the nearest alternative (mean of the last two of ten checkpoints) is in the table; RL-2 has final returns only"),
    ("the supervised collection's choices", "5.8 million runs, the slow step of the pipeline; outside this task"),
    ("budgets other than 15", "in rev5_budgets.py"),
    ("cluster unit of the bootstrap", "in rev5_dependence.py"),
    ("which search sizes are displayed, shrink_top and leave-one-seed-out, the predictor and its thirds, pilot thresholds, ICC bin edges", "these belong to Sections 3.2, 3.4, 3.5 and 3.7 and do not enter the headlines above"),
    ("'clearly better' at 1.96 Monte Carlo standard errors", "a wording choice; see rev5_dependence.py part (c)"),
]


# ----------------------------------------------------------------------------------------------- data
def raw_rl1(f):
    d = pd.read_csv(f, usecols=["config_id", "training_steps", "performance", "seed"])
    ts, cs, ss = (np.sort(d[c].unique()) for c in ("training_steps", "config_id", "seed"))
    Y = np.full((len(cs), len(ss), len(ts)), np.nan)
    Y[np.searchsorted(cs, d.config_id), np.searchsorted(ss, d.seed), np.searchsorted(ts, d.training_steps)] = d.performance
    return Y


def raw_rl2(f):
    return np.array([np.array(num.findall(s), dtype=float) for s in pd.read_csv(f).performance])


def apply_floor(Y, rule):
    v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); ok = np.isfinite(Y)
    if rule == "q1_3iqr":
        fl = q1 - 3 * (q3 - q1); return np.maximum(np.where(ok, Y, fl), fl)
    if rule == "q1_1.5iqr":
        fl = q1 - 1.5 * (q3 - q1); return np.maximum(np.where(ok, Y, fl), fl)
    if rule == "noclip_missing_q1_3iqr":
        return np.where(ok, Y, q1 - 3 * (q3 - q1))
    if rule == "min_finite":
        return np.where(ok, Y, v.min())
    raise ValueError(rule)


def icc(F):
    S = F.shape[1]; msb = S * F.mean(1).var(ddof=1); msw = F.var(1, ddof=1).mean(); sb = max((msb - msw) / S, 0)
    return sb / (sb + msw + 1e-12)


# ----------------------------------------------------------------------------------------------- headline blocks
def rel_block(F, opt, rng, nP):
    C, S = F.shape; k = max(2, C * opt["topq"][0] // opt["topq"][1]); cen = (lambda Z: Z.mean(1)) if opt["topq_by"] == "mean" else (lambda Z: np.median(Z, 1))
    o = {"rel_all": icc(F), "rel_topq_same": icc(F[np.argsort(-cen(F), kind="stable")[:k]])}; cf = []
    nP = max(2, int(round(nP * opt["np_scale"])))
    for _ in range(NSPLIT):
        perm = rng.permutation(S); noise = rng.random(C); c = cen(F[:, perm[:nP]])
        top = (np.lexsort((noise, -c)) if opt["tie"] == "random" else np.argsort(-c, kind="stable"))[:k]; cf.append(icc(F[top][:, perm[nP:]]))
    o["rel_topq_cross"] = float(np.mean(cf))
    return o, {"rel_all": 0.0, "rel_topq_same": 0.0, "rel_topq_cross": float(np.std(cf, ddof=1) / np.sqrt(NSPLIT))}


def scale_of(F, tr, seeds, opt):
    if opt["scale"] == "seed_sd":
        if opt["scale_source"] == "all_seeds":
            return np.sqrt(F.var(1, ddof=1).mean()) + 1e-12
        return np.concatenate([np.sqrt(F[:, seeds[i:i + 100]].var(2, ddof=1).mean(0)) for i in range(0, seeds.shape[0], 100)]) + 1e-12
    base = F.mean(1)[None, :] if opt["scale_source"] == "all_seeds" else tr
    hi, lo = {"p95_med": (95, 50), "p90_med": (90, 50), "iqr": (75, 25)}[opt["scale"]]
    return np.percentile(base, hi, axis=1) - np.percentile(base, lo, axis=1) + 1e-12


def score_of(tr, opt):
    if opt["score"] == "rank":
        return pct_rank(tr, opt["rank_ties"])
    if opt["score"] == "norm":
        med = np.median(tr, axis=1, keepdims=True); p95 = np.percentile(tr, 95, axis=1, keepdims=True); return np.clip((tr - med) / (p95 - med + 1e-12), -1, 1.5)
    return (tr >= np.percentile(tr, 90, axis=1, keepdims=True)).astype(float)


def search_block(Y, opt, rng, rl1, draw=None):
    F = Y[:, :, -1] if rl1 else Y; C, S = F.shape; d = draw or Draw(rng, R, C, S); half = S // 2; cache = {}; tie = opt["tie"]; rows = d.rows

    def truth_of(nsel):
        key, seeds = ("half", d.perm[:, half:]) if opt["truth"] == "half" else (nsel, d.perm[:, nsel:]) if opt["truth"] == "all_unused" else ("k", d.perm[:, half:half + opt["truth"]])
        if key not in cache:
            tr = seed_mean(F, seeds); cache[key] = (tr, scale_of(F, tr, seeds, opt), score_of(tr, opt))
        return cache[key]

    one = F[:, d.perm[:, 0]].T; tr1, sc1, pr1 = truth_of(1); o = {"rank1": spearman_rows(one, tr1)}
    guard = (lambda sc: np.where(np.asarray(sc) < 1e-9, np.nan, sc)) if opt["scale_guard"] == "drop" else (lambda sc: sc)
    c = pick_best(one, d.order[:, :64], tie); o["infl64_n1"] = (one[rows, c] - tr1[rows, c]) / guard(sc1)
    M3 = seed_mean(F, d.perm[:, :3]); tr3, sc3, _ = truth_of(3); c = pick_best(M3, d.order[:, :64], tie); o["infl64_n3"] = (M3[rows, c] - tr3[rows, c]) / guard(sc3)
    zero_scale = float(np.mean(np.broadcast_to(np.asarray(sc1) < 1e-9, (d.R,))))
    k_rs = 14 if opt["equal_spend"] else 15
    M2 = seed_mean(F, d.perm[:, :2]); _, _, pr2 = truth_of(2)
    o["n2_15"] = pr2[rows, pick_best(M2, d.order[:, :7], tie)] - pr2[rows, pick_best(one, d.order[:, :k_rs], tie)]
    if rl1:
        G = {t: Y[:, d.perm[:, 0], t - 1].T for t in set(opt["rungs"]) | {T}}
        o["sh_15"] = pr1[rows, sh_pick(G, d.order, 15, opt["rungs"], opt["eta"], tie)] - pr1[rows, pick_best(one, d.order[:, :k_rs], tie)]
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")           # a landscape whose scale is zero in every repetition gives an all-nan inflation
        return ({k: float(np.nanmean(v)) for k, v in o.items()}, {k: float(np.nanstd(v, ddof=1) / np.sqrt(max(1, np.isfinite(v).sum()))) for k, v in o.items()}, zero_scale)


def variant(raw, opt, rl1):
    Y = apply_floor(raw, opt["floor"])
    if rl1 and opt["final"] == "mean_last2":
        Y = Y.copy(); Y[:, :, -1] = Y[:, :, -2:].mean(2)
    return Y


def summarise(vals, envs, coll):
    """vals: {headline: array over landscapes} -> {headline: (point, lo, hi)}"""
    return {h: cluster_ci(v, envs, STAT[STATNAME[h]], NBOOT, 17) for h, v in vals.items()}


def reading(h, coll, s):
    name, fn = READING.get(f"{h}|{coll}", READING.get(h)); return name, bool(fn(*s))


if __name__ == "__main__":
    t0 = time.time(); res = {"settings": {"R": R, "nsplit": NSPLIT, "nboot": NBOOT, "seed": rb.SEED, "default": {k: str(v) for k, v in DEFAULT.items()}}, "collections": {}}
    data = {"RL-1": {}, "RL-2": {}}
    for f in sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
        raw = raw_rl1(f); ref = arl_v2.load(f)[0]; assert np.array_equal(apply_floor(raw, "q1_3iqr"), ref), f
        if np.ptp(ref[:, :, -1]) >= 1e-12:
            data["RL-1"][os.path.basename(f)[:-4]] = raw
    for f in rl2_files():
        raw = raw_rl2(f); ref = load_rl2(f); assert np.array_equal(apply_floor(raw, "q1_3iqr"), ref), f
        if np.ptp(ref.mean(1)) >= 1e-9:
            data["RL-2"][os.path.basename(f)[:-4]] = raw
    print(f"default floor reproduces arl_v2.load and load_rl2 exactly on {len(data['RL-1'])} + {len(data['RL-2'])} landscapes; {R} repetitions per landscape and specification, {NSPLIT} splits for the cross-fitted quarter, {NBOOT} bootstrap resamples")

    for coll in ("RL-1", "RL-2"):
        rl1 = coll == "RL-1"; names = list(data[coll]); meta = rb.rl1_meta if rl1 else rb.rl2_meta; envs = np.array([meta(n)["env"] for n in names]); nP = 4 if rl1 else 20
        heads = [h for h in HEAD if rl1 or h != "sh_15"]

        zero = {}

        def run(opt, blocks):
            vals = {h: np.full(len(names), np.nan) for h in heads}; ses = {h: np.zeros(len(names)) for h in heads}
            for j, n in enumerate(names):
                Y = variant(data[coll][n], opt, rl1); F = Y[:, :, -1] if rl1 else Y
                if blocks in ("rel", "both"):
                    v, s = rel_block(F, opt, rb.rng_for(n, 8), nP)
                    for h in v:
                        vals[h][j] = v[h]; ses[h][j] = s[h]
                if blocks in ("search", "both"):
                    v, s, zs = search_block(Y, opt, rb.rng_for(n, 7), rl1); zero[n] = zs
                    for h in v:
                        vals[h][j] = v[h]; ses[h][j] = s[h]
            return vals, ses

        base, base_se = run(DEFAULT, "both"); S0 = summarise(base, envs, coll); zero0 = dict(zero)
        # Monte Carlo standard error of each summary (perturb each landscape by its own Monte Carlo error)
        mc = {h: float(np.std([STAT[STATNAME[h]](base[h] + np.random.default_rng(i).standard_normal(len(names)) * base_se[h]) for i in range(300)], ddof=1)) for h in heads}
        # landscape properties used by the two exclusion rows (from the default data)
        prop = {}
        for n in names:
            raw = data[coll][n]; Y = apply_floor(raw, "q1_3iqr"); v = raw[np.isfinite(raw)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1); F = Y[:, :, -1] if rl1 else Y; rawF = raw[:, :, -1] if rl1 else raw
            m = F.mean(1); sd = np.sqrt(F.var(1, ddof=1).mean())
            prop[n] = {"share_at_floor_all_values": float(((raw < fl) | ~np.isfinite(raw)).mean()), "share_clipped": float((raw < fl).mean()), "share_missing": float((~np.isfinite(raw)).mean()),
                       "share_at_floor_final": float(((rawF < fl) | ~np.isfinite(rawF)).mean()), "scale_over_seed_sd": float((np.percentile(m, 95) - np.median(m)) / (sd + 1e-12)),
                       "share_configs_at_lowest_mean": float((m <= m.min() + 1e-6 * (np.ptp(m) + 1e-12)).mean()), "median_config_at_lowest_mean": bool(np.median(m) <= m.min() + 1e-6 * (np.ptp(m) + 1e-12))}
        for n in names:
            prop[n]["share_of_repetitions_with_zero_scale"] = zero0[n]
        zs = [n for n in names if zero0[n] > 0]
        print(f" Landscapes where the scale unit (95th percentile - median of the truth) is zero in some repetitions: {len(zs)}: " + ", ".join(f"{n} ({zero0[n]:.0%} of repetitions)" for n in zs))
        heavy = [n for n in names if prop[n]["share_at_floor_all_values"] > 0.10]
        degen = [n for n in names if prop[n]["scale_over_seed_sd"] < 1 or prop[n]["share_configs_at_lowest_mean"] > 0.5]
        print(f"\n================ {coll}: {len(names)} landscapes, {len(set(envs.tolist()))} environments")
        print(" Default, recomputed here, against the draft:")
        cmp_rows = {}
        for h in heads:
            dv, dR = DRAFT[coll][h]; mc_draft = 0.0 if dR is None else mc[h] * np.sqrt((NSPLIT if h == "rel_topq_cross" else R) / dR); tol = 2 * np.sqrt(mc[h] ** 2 + mc_draft ** 2) + (0.0005 if h in ("sh_15", "n2_15") else 0.005)      # the original analysis prints search differences to 3 decimals, the rest to 2
            differs = abs(S0[h][0] - dv) > tol
            cmp_rows[h] = {"recomputed": S0[h][0], "lo": S0[h][1], "hi": S0[h][2], "statistic": STATNAME[h], "mc_se": mc[h], "draft": dv, "mc_se_draft_approx": mc_draft, "differs_beyond_mc_and_rounding": bool(differs),
                           "reading": reading(h, coll, S0[h])[0], "reading_holds": reading(h, coll, S0[h])[1], "mean": float(np.nanmean(base[h])), "median": float(np.nanmedian(base[h]))}
            print(f"  {h:15s} {STATNAME[h]:6s} {S0[h][0]:+.3f} [{S0[h][1]:+.3f}, {S0[h][2]:+.3f}]  MC se {mc[h]:.4f} | draft {dv:+.3f} (its MC se about {mc_draft:.4f}) | {'DIFFERS beyond Monte Carlo error and rounding' if differs else 'agrees'} | reading '{reading(h, coll, S0[h])[0]}': {reading(h, coll, S0[h])[1]}")
        print(f" Heavy clipping (more than 10% of all values clipped or missing): {len(heavy)}: " + ", ".join(f"{n} ({prop[n]['share_at_floor_all_values']:.0%}: clipped {prop[n]['share_clipped']:.0%}, missing {prop[n]['share_missing']:.0%}; final checkpoint {prop[n]['share_at_floor_final']:.0%})" for n in heavy))
        print(f" Degenerate scale ((95th percentile - median of configuration means) below one seed standard deviation, or more than half the configurations at the lowest mean): {len(degen)}: "
              + ", ".join(f"{n} (ratio {prop[n]['scale_over_seed_sd']:.2f}, at lowest {prop[n]['share_configs_at_lowest_mean']:.0%})" for n in degen))
        rows = []

        def add(choice, dflt, alt, vals, keep, affected, unit=()):
            S1 = summarise({h: v[keep] for h, v in vals.items()}, envs[keep], coll); cells = {}
            for h in heads:
                if h not in affected:
                    cells[h] = None; continue
                r0 = reading(h, coll, S0[h])[1]; r1 = reading(h, coll, S1[h])[1]; moved = None if h in unit else bool(not (S0[h][1] <= S1[h][0] <= S0[h][2]))
                cells[h] = {"value": S1[h][0], "lo": S1[h][1], "hi": S1[h][2], "default": S0[h][0], "reading_holds": r1, "conclusion_changes": bool(r0 != r1), "moved_outside_default_interval": moved, "unit_changed": h in unit,
                            "paired_mean_shift": float(np.nanmean(vals[h][keep] - base[h][keep])), "landscapes_positive": int((vals[h][keep] > 0).sum()), "n": int(keep.sum())}
            rows.append({"choice": choice, "default": dflt, "alternative": alt, "cells": cells, "any_conclusion_changes": any(c and c["conclusion_changes"] for c in cells.values())})
            def cell(h):
                c = cells[h]
                if c is None:
                    return "       =       "
                return f"{c['value']:+.3f}" + ("u" if c["unit_changed"] else "") + ("*" if c["conclusion_changes"] else "") + ("!" if c["moved_outside_default_interval"] else "")
            print(f"  {choice[:34]:34s} | {alt[:62]:62s} | " + " | ".join(f"{cell(h):>12s}" for h in heads), flush=True)

        allk = np.ones(len(names), bool)
        print("\n Table: one alternative at a time. '=' not affected by the choice; '*' the draft's reading changes; '!' outside the default's 95% interval; 'u' the unit of the quantity changed")
        print(f"  {'choice':34s} | {'alternative':62s} | " + " | ".join(f"{h:>12s}" for h in heads))
        print(f"  {'DEFAULT':34s} | {'':62s} | " + " | ".join(f"{S0[h][0]:+12.3f}" for h in heads))
        print(f"  {'  95% interval, lower':34s} | {'':62s} | " + " | ".join(f"{S0[h][1]:+12.3f}" for h in heads))
        print(f"  {'  95% interval, upper':34s} | {'':62s} | " + " | ".join(f"{S0[h][2]:+12.3f}" for h in heads))
        for choice, dflt, alt, over, blocks, colls, unit in SPECS:
            if coll not in colls:
                continue
            opt = dict(DEFAULT); opt.update({k: (v[coll] if isinstance(v, dict) else v) for k, v in over.items()})
            v1, _ = run(opt, blocks); vals = {h: (v1[h] if np.isfinite(v1[h]).any() else base[h]) for h in heads}
            relh = ("rel_all", "rel_topq_same", "rel_topq_cross"); affected = [h for h in heads if (blocks == "both") or (blocks == "rel") == (h in relh)]
            # a choice can only affect what it enters: narrow the list further
            narrow = {"scale": ("infl64_n1", "infl64_n3"), "scale_source": ("infl64_n1", "infl64_n3"), "scale_guard": ("infl64_n1", "infl64_n3"), "rank_ties": ("sh_15", "n2_15"), "score": ("sh_15", "n2_15"), "equal_spend": ("sh_15", "n2_15"), "rungs": ("sh_15",),
                      "topq": ("rel_topq_same", "rel_topq_cross"), "topq_by": ("rel_topq_same", "rel_topq_cross"), "np_scale": ("rel_topq_cross",), "tie": ("rel_topq_cross", "infl64_n1", "infl64_n3", "sh_15", "n2_15")}
            for k in over:
                if k in narrow:
                    affected = [h for h in affected if h in narrow[k]]
            add(choice, dflt, alt, vals, allk, affected, unit)
        add("landscapes included", "all", f"without the {len(heavy)} with heavy clipping", base, np.array([n not in heavy for n in names]), heads)
        add("landscapes included", "all", f"without the {len(degen)} with a degenerate scale", base, np.array([n not in degen for n in names]), heads)
        # summary statistic: the other of mean / median
        other = {h: cluster_ci(base[h], envs, STAT["median" if STATNAME[h] == "mean" else "mean"], NBOOT, 17) for h in heads}; cells = {}
        for h in heads:
            r0 = reading(h, coll, S0[h])[1]; r1 = reading(h, coll, other[h])[1]
            cells[h] = {"value": other[h][0], "lo": other[h][1], "hi": other[h][2], "default": S0[h][0], "reading_holds": r1, "conclusion_changes": bool(r0 != r1), "moved_outside_default_interval": bool(not (S0[h][1] <= other[h][0] <= S0[h][2])), "unit_changed": False}
        rows.append({"choice": "summary over landscapes", "default": "median for reliability, ranking, inflation; mean for search differences", "alternative": "the other one", "cells": cells, "any_conclusion_changes": any(c["conclusion_changes"] for c in cells.values())})
        print(f"  {'summary over landscapes':34s} | {'mean where the default is the median, and the reverse':62s} | " + " | ".join(f"{(('%+.3f' % cells[h]['value']) + ('*' if cells[h]['conclusion_changes'] else '') + ('!' if cells[h]['moved_outside_default_interval'] else '')):>12s}" for h in heads))
        print(" Intervals of the cells whose reading changes or that left the default interval:")
        for r in rows:
            for h, c in r["cells"].items():
                if c and (c["conclusion_changes"] or c["moved_outside_default_interval"]):
                    print(f"   {r['choice']} -> {r['alternative']}: {h} {c['default']:+.3f} -> {c['value']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]" + ("  READING CHANGES ('%s' now %s)" % (reading(h, coll, S0[h])[0], c["reading_holds"]) if c["conclusion_changes"] else "") + ("  (unit changed)" if c["unit_changed"] else ""))
        res["collections"][coll] = {"landscapes": names, "default": cmp_rows, "rows": rows, "heavy_clipping": heavy, "degenerate_scale": degen, "properties": prop,
                                    "per_landscape_default": {h: dict(zip(names, np.round(base[h], 5).tolist())) for h in heads}}
        print(f"  [{coll} done, {time.time() - t0:.0f} s]", flush=True)
    print("\nChoices not varied here, and why:")
    for c, why in NOT_VARIED:
        print(f"  - {c}: {why}")
    res["not_varied"] = [{"choice": c, "reason": w} for c, w in NOT_VARIED]
    json.dump(res, open("pilots/out/rev5_specification.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"\ndone in {time.time() - t0:.0f} s")
