"""Secondary read-outs of pilots/out/rev7_gap8_estimators.json (no new computation on the data).
Written after the main run had been seen; every quantity here is a post-hoc summary of saved per-landscape values.

Run:  python -I -B pilots/rev7_gap8_digest.py     writes pilots/out/rev7_gap8_digest.log and .json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, sys
import numpy as np
sys.dont_write_bytecode = True
SRC = "pilots/out/rev7_gap8_estimators.json"; OUT = "pilots/out/rev7_gap8_digest"
d = json.load(open(SRC)); L = d["per_landscape"]; names = [r["name"] for r in L]; lines = []; J = {}
MAIN = [(k, n) for k in (4, 8, 16) for n in (3, 5)]; ALLC = MAIN + [(64, 3), (64, 5)]
V = lambda kind, key, a, f: np.array([r[kind]["cells"][key][a][f] for r in L])


def say(s=""):
    print(s); lines.append(s)


say(f"source {SRC}; cells in the order best of 4 / 8 / 16 on 3 and 5 seeds unless stated; unit: pooled seed SDs")
say("\n1. Shrinkage on the two Acrobot landscapes: rank among 19 landscapes by most negative bias and by highest RMSE ratio to naive; landscapes in which |shrink bias| exceeds the naive bias; range of RMSE shrink / naive; landscapes in which shrink has the higher RMSE")
for k, n in ALLC:
    key = f"k{k}_n{n}"; b = V("real", key, "shrink", "bias"); ratio = V("real", key, "shrink", "rmse") / V("real", key, "naive", "rmse"); ob = list(np.argsort(b)); orr = list(np.argsort(-ratio))
    ra = {nm: [ob.index(names.index(nm)) + 1, orr.index(names.index(nm)) + 1] for nm in ("dqn_cc_acrobot", "ppo_cc_acrobot")}
    worse = [names[i] for i in np.flatnonzero(V("real", key, "shrink", "d_naive") > 0)]; over = int(((b < 0) & (-b > V("real", key, "naive", "bias"))).sum())
    J[f"acrobot|{key}"] = {"rank_bias_ratio": ra, "abs_bias_above_naive": over, "ratio_min_max": [float(ratio.min()), float(ratio.max())], "shrink_worse_than_naive": worse}
    say(f"   best of {k:2d} on {n}: ranks (bias, ratio) dqn {ra['dqn_cc_acrobot']}, ppo {ra['ppo_cc_acrobot']}; |shrink bias| > naive bias in {over} of 19; ratio {ratio.min():.2f} to {ratio.max():.2f}; shrink worse than naive in {len(worse)}: {', '.join(worse)}")
say("\n2. Bias by estimator over the six main cells: range of the median over landscapes; range over single landscapes (landscape of the minimum, of the maximum)")
for a in ("shrink", "shrink_top", "formula", "loso", "tt", "bbc", "boot_max", "fresh_m1", "pool_m1", "shrink_fresh_m1", "ivw_m1", "ivw_fv_m1", "cu_m1", "cu_own_m1", "cu_m2", "cu_own_m2"):
    bs = np.array([V("real", f"k{k}_n{n}", a, "bias") for k, n in MAIN]); md = np.median(bs, 1); i0 = int(np.argmin(bs.min(0))); i1 = int(np.argmax(bs.max(0)))
    J[f"bias|{a}"] = {"median_min_max": [float(md.min()), float(md.max())], "landscape_min_max": [float(bs.min()), float(bs.max())], "argmin": names[i0], "argmax": names[i1]}
    say(f"   {a:16s} median {md.min():+.3f} to {md.max():+.3f}; single landscapes {bs.min():+.3f} ({names[i0]}) to {bs.max():+.3f} ({names[i1]})")
say("\n3. Median over landscapes of the per-landscape RMSE ratio, six main cells, RL-2 and normal twins")
for a, ref in (("shrink", "naive"), ("formula", "naive"), ("shrink_fresh_m1", "pool_m1"), ("cu_m1", "pool_m1"), ("cu_own_m1", "pool_m1"), ("shrink", "fresh_m1")):
    for kind in ("real", "normal"):
        r = [float(np.median(V(kind, f"k{k}_n{n}", a, "rmse") / V(kind, f"k{k}_n{n}", ref, "rmse"))) for k, n in MAIN]; J[f"ratio|{a}|{ref}|{kind}"] = r
        say(f"   {a} / {ref}, {'RL-2' if kind == 'real' else 'normal'}: " + ", ".join(f"{x:.2f}" for x in r))
say("\n4. Ratio of the RL-2 median RMSE to the normal twins' median RMSE, six main cells")
for a in ("naive", "shrink", "shrink_top", "formula", "loso", "tt", "bbc", "boot_max", "fresh_m1", "pool_m1", "shrink_fresh_m1", "cu_m1", "cu_own_m1"):
    r = [float(np.median(V("real", f"k{k}_n{n}", a, "rmse")) / np.median(V("normal", f"k{k}_n{n}", a, "rmse"))) for k, n in MAIN]; J[f"real_over_normal|{a}"] = r
    say(f"   {a:16s} " + ", ".join(f"{x:.2f}" for x in r))
say("\n5. Normal twins: landscapes of 19 with RMSE below naive (of which within 2 Monte Carlo s.e. of zero, either sign), and the median difference")
for a in ("shrink", "shrink_top", "formula", "tt", "bbc", "fresh_m1", "pool_m1", "cu_m1"):
    row = []
    for k, n in MAIN:
        key = f"k{k}_n{n}"; dn = V("normal", key, a, "d_naive"); s = V("normal", key, a, "d_naive_se"); row.append(f"{int((dn < 0).sum())} ({int((np.abs(dn) < 2 * s).sum())}) {np.median(dn):+.3f}")
        J[f"normal_vs_naive|{a}|{key}"] = [int((dn < 0).sum()), int((np.abs(dn) < 2 * s).sum()), float(np.median(dn))]
    say(f"   {a:10s} " + "; ".join(row))
say("\n6. Two-stage estimators on the Acrobot landscapes, m = n, six main cells: bias of pooled / shrink + fresh / cu / cu_own; RMSE over pooled's for shrink + fresh / cu")
for nm in ("dqn_cc_acrobot", "ppo_cc_acrobot"):
    c = L[names.index(nm)]["real"]["cells"]
    for k, n in MAIN:
        x = c[f"k{k}_n{n}"]; say(f"   {nm} best of {k:2d} on {n}: {x['pool_m1']['bias']:+.3f} / {x['shrink_fresh_m1']['bias']:+.3f} / {x['cu_m1']['bias']:+.3f} / {x['cu_own_m1']['bias']:+.3f}; {x['shrink_fresh_m1']['rmse'] / x['pool_m1']['rmse']:.2f} / {x['cu_m1']['rmse'] / x['pool_m1']['rmse']:.2f}")
say("\n7. ppo_cc_continuous_mountain_car, naive / shrink bias, all eight cells: " + "; ".join(f"{L[names.index('ppo_cc_continuous_mountain_car')]['real']['cells'][f'k{k}_n{n}']['naive']['bias']:+.2f} / {L[names.index('ppo_cc_continuous_mountain_car')]['real']['cells'][f'k{k}_n{n}']['shrink']['bias']:+.2f}" for k, n in ALLC))
say("\n8. Search-alone estimators against the fresh-seed mean at m = n: landscapes of 19 with lower RMSE, range over the six main cells")
S = d["summary"]
for a in ("shrink", "shrink_top", "formula", "loso", "tt", "bbc", "boot_max"):
    w = [S[f"real|k{k}_n{n}|{a}|d_fresh"]["landscapes_lower"] for k, n in MAIN]; wn = [S[f"real|k{k}_n{n}|{a}|d_naive"]["landscapes_lower"] for k, n in MAIN]; e = [S[f"real|k{k}_n{n}|{a}|d_naive"]["envs_lower"] for k, n in MAIN]
    J[f"wins|{a}"] = {"vs_fresh": w, "vs_naive": wn, "envs_vs_naive": e}; say(f"   {a:10s} below fresh in {min(w)} to {max(w)} ({w}); below naive in {min(wn)} to {max(wn)} ({wn}); environments of 10 below naive {e}")
open(OUT + ".log", "w").write("\n".join(lines) + "\n"); json.dump(J, open(OUT + ".json", "w"), indent=1)
