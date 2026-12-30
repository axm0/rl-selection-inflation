"""Separate check, statement (e): cost of five seeds per configuration at 15 runs and its order-statistics part, RL-1 (and RL-2).
Own loops. Per repetition: one seed permutation, selection side = first half, truth = second half; 15 configurations drawn.
  one-seed search of 15: winner by selection seed 0.     five-seed search of 3 (the first 3 drawn): winner by 5 seeds.
  hi(k): winner chosen on the truth means themselves;  lo(k): winner chosen on all selection-side seeds.
Unit: top-quarter seed SD (root mean seed variance of the best quarter by all-seed mean)."""
import json, math, sys, time
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_load, a6_core as co
R = 40000; CH = 10000; T0 = time.time(); out = {}
for coll in ("RL-1", "RL-2"):
    res = []
    for li, (name, env, algo, Y) in enumerate(a6_load.load(coll)):
        rng = np.random.default_rng([1, 67, li, len(coll)]); C, S = Y.shape; h = S // 2; tol = 1e-9 * np.ptp(Y)
        v = Y.var(1, ddof=1); top = np.argsort(-Y.mean(1), kind="stable")[: C // 4]; sd_top = math.sqrt(v[top].mean()); acc = {a: [] for a in ("v15_1", "v3_5", "hi3", "hi15", "lo3", "lo15")}
        for c0 in range(0, R, CH):
            cf = co.draw_cfgs(rng, CH, C, 15); sp = co.draw_seeds(rng, CH, S); G = Y[cf[:, :, None], sp[:, None, :]]; r = np.arange(CH)
            T = G[:, :, h:].mean(2); X1 = G[:, :, 0]; X5 = G[:, :, :5].mean(2); XL = G[:, :, :h].mean(2)
            acc["v15_1"].append(T[r, co.first_max(X1, tol)]); acc["v3_5"].append(T[r, co.first_max(X5[:, :3], tol)])
            acc["hi3"].append(T[:, :3].max(1)); acc["hi15"].append(T.max(1)); acc["lo3"].append(T[r, co.first_max(XL[:, :3], tol)]); acc["lo15"].append(T[r, co.first_max(XL, tol)])
        a = {k: np.concatenate(x) / sd_top if sd_top > 0 else np.full(R, np.nan) for k, x in acc.items()}
        rec = {"name": name, "env": env, "sd_top": sd_top, "sd_pool": math.sqrt(v.mean()), "cost": float((a["v3_5"] - a["v15_1"]).mean()), "cost_se": co.bse(a["v3_5"] - a["v15_1"]),
               "os_hi": float((a["hi3"] - a["hi15"]).mean()), "os_lo": float((a["lo3"] - a["lo15"]).mean()), "os_hi_se": co.bse(a["hi3"] - a["hi15"]), "os_lo_se": co.bse(a["lo3"] - a["lo15"])}
        res.append(rec)
    out[coll] = res; env = [r["env"] for r in res]; g = lambda k: np.array([r[k] for r in res]); mc = lambda k: math.sqrt((g(k) ** 2).sum()) / len(res)
    ci = co.cluster_boot(g("cost"), env, stat=np.mean)
    print(f"{coll}: five seeds at 15 runs, top-quarter seed SDs, MEAN over {len(res)} landscapes: cost {g('cost').mean():+.3f} (mc {mc('cost_se'):.3f}) [{ci[1]:+.2f}, {ci[2]:+.2f}]; order-statistics part lo {g('os_lo').mean():+.3f} (mc {mc('os_lo_se'):.3f}) hi {g('os_hi').mean():+.3f} (mc {mc('os_hi_se'):.3f})")
    print(f"   MEDIAN over landscapes: cost {np.median(g('cost')):+.3f}; os lo {np.median(g('os_lo')):+.3f}; os hi {np.median(g('os_hi')):+.3f}; landscapes where |os_lo| > |cost|: {int((g('os_lo') < g('cost')).sum())} of {len(res)}; where |os_hi| > |cost|: {int((g('os_hi') < g('cost')).sum())}")
    o = np.argsort(g("cost")); print("   most negative costs:", [(res[i]["name"], round(res[i]["cost"], 2), round(res[i]["sd_top"] / res[i]["sd_pool"], 3)) for i in o[:5]], "; share of the mean cost from the 5 most negative landscapes: %.2f" % (g("cost")[o[:5]].sum() / g("cost").sum()))
    print(f"   in pooled seed SDs instead: cost {np.mean(g('cost') * g('sd_top') / g('sd_pool')):+.3f}, os lo {np.mean(g('os_lo') * g('sd_top') / g('sd_pool')):+.3f}, os hi {np.mean(g('os_hi') * g('sd_top') / g('sd_pool')):+.3f}   [{time.time() - T0:.0f}s]", flush=True)
json.dump(out, open(a6_load.SCR + "/a6_e_s1.json", "w"))
