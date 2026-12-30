"""The numbers of the abstract, of the claims of Section 1 and of the worked example, from the outputs of
pilots/v10_own_recompute.py, one column per seed.   python -I pilots/v10_own_summary.py  [writes pilots/out/v10_own_summary.json]"""
import glob, json, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "out")
SIX = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]; DS = ("ARLBench", "Risk-Aware ARLBench")
def seeds(part): return sorted(int(re.search(r"_s(\d+)\.json$", f).group(1)) for f in glob.glob(os.path.join(O, f"v10_own_recompute_{part}_s*.json")))
def load(part, s): return json.load(open(os.path.join(O, f"v10_own_recompute_{part}_s{s}.json")))
rows = {}
def put(key, seed, value): rows.setdefault(key, {})[seed] = value

for s in seeds("A"):
    A = load("A", s)
    put("scale: landscapes", s, sum(A["scale"][d]["landscapes"] for d in DS)); put("scale: runs", s, sum(A["scale"][d]["runs"] for d in DS))
    for d in DS:
        L = [r for r in A["landscapes"].values() if r["dataset"] == d]; own = []; pooled = []; ratio = []; rel = []; flags = []
        for k, n in SIX:
            key = f"k{k}_n{n}"; o = np.array([r["cells"][key]["inflation_own_se"] for r in L]); p = np.array([r["cells"][key]["inflation_pooled_sd"] for r in L]); f = np.array([r["cells"][key]["formula_pooled_sd"] for r in L])
            own.append(float(np.median(o))); pooled.append(float(np.median(p))); ratio.append(float(np.median(f) / np.median(p))); rel.append(float(np.median(np.abs(f - p) / p))); flags.append(int(sum(r["cells"][key]["zero_se_share"] > 0.05 for r in L)))
            put(f"{d}: inflation, own standard errors, median, best of {k} on {n}", s, own[-1]); put(f"{d}: inflation, pooled seed SDs, median, best of {k} on {n}", s, pooled[-1])
            put(f"{d}: own standard errors, quartiles, best of {k} on {n}", s, [float(x) for x in np.percentile(o, [25, 75])]); put(f"{d}: zero-error-bar landscapes, best of {k} on {n}", s, flags[-1])
        put(f"{d}: own standard errors, six sizes, low", s, min(own)); put(f"{d}: own standard errors, six sizes, high", s, max(own))
        put(f"{d}: pooled seed SDs, six sizes, low", s, min(pooled)); put(f"{d}: pooled seed SDs, six sizes, high", s, max(pooled))
        put(f"{d}: formula / measured, ratio of medians, low", s, min(ratio)); put(f"{d}: formula / measured, ratio of medians, high", s, max(ratio))
        put(f"{d}: formula, median relative error per landscape, low", s, min(rel)); put(f"{d}: formula, median relative error per landscape, high", s, max(rel))
    L2 = sorted((r["cells"]["k16_n3"]["inflation_own_se"], nm) for nm, r in A["landscapes"].items() if r["dataset"] == DS[1]); put("example: median landscape of Risk-Aware ARLBench at best of 16 on 3", s, L2[len(L2) // 2][1])
    for nm, tag in (("dqn_cc_acrobot", "DQN"), ("ppo_cc_acrobot", "PPO")):
        c = A["landscapes"][nm]["cells"]["k16_n3"]
        for a in ("search_time_score", "held_out_mean", "inflation_raw", "own_se_raw"): put(f"example: {tag} on Acrobot, best of 16 on 3, {a}", s, c[a])
    a, b = A["landscapes"]["dqn_cc_acrobot"]["cells"]["k16_n3"], A["landscapes"]["ppo_cc_acrobot"]["cells"]["k16_n3"]
    put("example: reported gap, PPO minus DQN", s, b["search_time_score"] - a["search_time_score"]); put("example: held-out gap, PPO minus DQN", s, b["held_out_mean"] - a["held_out_mean"])
for s in seeds("B"):
    B = load("B", s); L = B["landscapes"]; put("normal baseline, 3 seeds", s, B["normal_baseline"]["n3"]); put("normal baseline, 5 seeds", s, B["normal_baseline"]["n5"]); cov = []
    for k, n in SIX:
        key = f"k{k}_n{n}"
        put(f"fresh at m = n better than search-time, landscapes of 19, best of {k} on {n}", s, int(sum(r["cells"][key]["rmse_fresh"] < r["cells"][key]["rmse_search"] for r in L.values())))
        put(f"fresh at m = n + 2 better, landscapes of 19, best of {k} on {n}", s, int(sum(r["cells"][key]["rmse_fresh_plus2"] < r["cells"][key]["rmse_search"] for r in L.values())))
        put(f"pooled better than search-time, landscapes of 19, best of {k} on {n}", s, int(sum(r["cells"][key]["rmse_pooled"] < r["cells"][key]["rmse_search"] for r in L.values())))
        cov.append(float(np.median([r["cells"][key]["cover_without"] for r in L.values()]))); put(f"coverage without selection, median landscape, best of {k} on {n}", s, cov[-1])
        put(f"closest landscape: |fresh - search| / Monte Carlo s.e., best of {k} on {n}", s, float(min(abs(r["cells"][key]["fresh_minus_search"]) / r["cells"][key]["fresh_minus_search_mcse"] for r in L.values())))
    put("coverage without selection, median landscape, low", s, min(cov)); put("coverage without selection, median landscape, high", s, max(cov))
for s in seeds("C"):
    Cc = load("C", s)
    for d, D in Cc["datasets"].items():
        E = D["environments"]; put(f"{d}: environments with two algorithms", s, len(E)); ns = (3, 5) if d == DS[1] else (3,); ms = []; mf = []
        for n in ns:
            fa = [E[e]["cells"][f"{x}_n{n}"] for e in E for x in ("A16_B4", "B16_A4")]
            for a, lab in (("search_ahead", "reported ahead"), ("held_out_ahead", "ahead on held-out seeds"), ("fresh_ahead", "reported ahead on fresh seeds"), ("ahead_but_behind", "reported ahead but behind on held-out seeds")):
                put(f"{d}: 16 against 4 on {n} seeds, larger search {lab}, %", s, 100 * float(np.mean([c[a] for c in fa])))
            for k in (4, 8, 16):
                ms.append(100 * float(np.median([E[e]["cells"][f"equal_k{k}_n{n}"]["search_misordered"] for e in E]))); mf.append(100 * float(np.median([E[e]["cells"][f"equal_k{k}_n{n}"]["fresh_misordered"] for e in E])))
                put(f"{d}: equal searches, best of {k} on {n}, misordered by search-time scores, median environment, %", s, ms[-1]); put(f"{d}: equal searches, best of {k} on {n}, misordered by fresh-seed means, median environment, %", s, mf[-1])
        put(f"{d}: equal searches, search-time, low, %", s, min(ms)); put(f"{d}: equal searches, search-time, high, %", s, max(ms)); put(f"{d}: equal searches, fresh, low, %", s, min(mf)); put(f"{d}: equal searches, fresh, high, %", s, max(mf))
for s in seeds("D"):
    Dd = load("D", s)["landscapes"]
    for d in DS:
        L = [r for r in Dd.values() if r["dataset"] == d]
        for n in (2, 3, 5): put(f"{d}: {n} seeds against one at 15 runs, percentile rank, mean over landscapes", s, float(np.mean([r[f"rank_cost_n{n}"] for r in L]))); put(f"{d}: {n} seeds against one at 15 runs, top-quarter seed SDs, mean over landscapes", s, float(np.nanmean([r[f"return_cost_n{n}"] for r in L])))
json.dump(rows, open(os.path.join(O, "v10_own_summary.json"), "w"), indent=1)
pat = sys.argv[1] if len(sys.argv) > 1 else ""
for key, v in rows.items():
    if pat and not re.search(pat, key): continue
    vals = [v[s] for s in sorted(v)]
    f = lambda x: (f"{x:.4f}" if isinstance(x, float) else str(x)) if not isinstance(x, list) else "(" + ", ".join(f"{y:.4f}" for y in x) + ")"
    print(f"{key:110s} " + "  ".join(f(x) for x in vals))
