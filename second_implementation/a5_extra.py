"""Separate check: extra summaries for the wording checks. Uses own a5_ab (RL-1, exact) and a5_rl2_precise (RL-2) values and the main JSON files."""
import json, math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
log = c.Log(c.SC + "/a5_extra.log")
M1 = json.load(open(c.SC + "/a5_ab_RL-1_all.json")); P = json.load(open(c.SC + "/a5_rl2_precise.json"))["RL-2"]
D = {"RL-1": ([r["env"] for r in M1], {f"k{k}_n{n}": (np.array([r["exact"][f"k{k}_n{n}"]["meas"] for r in M1]), np.array([r["a"][f"k{k}_n{n}"] for r in M1])) for k in (4, 8, 16) for n in (3, 5)}),
     "RL-2": ([r["env"] for r in P], {f"k{k}_n{n}": (np.array([r[f"m_k{k}_n{n}"] for r in P]), np.array([r[f"a_k{k}_n{n}"] for r in P])) for k in (4, 8, 16) for n in (3, 5)})}
log("(a) collection level, own values. cell | median(a)/median(meas) [95% interval, environments resampled] | median over landscapes of (a)/meas [interval] | median |a - meas| in seed SDs | median relative error [interval] | landscapes within 20% | within a factor 2")
for coll, (env, cells) in D.items():
    env = np.array(env); ue = sorted(set(env)); g = [np.flatnonzero(env == u) for u in ue]; rng = np.random.default_rng(3)
    for key, (m, a) in cells.items():
        bs = []; bm = []; br = []
        for _ in range(4000):
            ii = np.concatenate([g[i] for i in rng.integers(0, len(ue), len(ue))]); bs.append(np.median(a[ii]) / np.median(m[ii])); bm.append(np.median(a[ii] / m[ii])); br.append(np.median(np.abs(a[ii] - m[ii]) / m[ii]))
        q = lambda x: f"[{np.percentile(x, 2.5):.2f}, {np.percentile(x, 97.5):.2f}]"
        log(f"{coll} {key:7s} | {np.median(a) / np.median(m):.2f} {q(bs)} | {np.median(a / m):.2f} {q(bm)} | {np.median(np.abs(a - m)):.3f} | {np.median(np.abs(a - m) / m) * 100:.1f}% {q(br)} | {(np.abs(a - m) / m <= 0.2).sum()} | {((a / m > 0.5) & (a / m < 2)).mean() * 100:.0f}%")
    allr = np.concatenate([a / m for m, a in cells.values()]); log(f"{coll} six cells pooled: (a)/meas 10th/50th/90th pct {np.percentile(allr, 10):.2f} / {np.percentile(allr, 50):.2f} / {np.percentile(allr, 90):.2f}; within factor 2: {np.mean((allr > 0.5) & (allr < 2)) * 100:.0f}%; ranges: ratio of medians {min(np.median(a) / np.median(m) for m, a in cells.values()):.2f} to {max(np.median(a) / np.median(m) for m, a in cells.values()):.2f}; median of ratios {min(np.median(a / m) for m, a in cells.values()):.2f} to {max(np.median(a / m) for m, a in cells.values()):.2f}; median rel err {min(np.median(np.abs(a - m) / m) for m, a in cells.values()) * 100:.1f}% to {max(np.median(np.abs(a - m) / m) for m, a in cells.values()) * 100:.1f}%")
S = json.load(open(c.ROOT + "/pilots/out/rev6_seeds_crossed.json"))
log("\n(f) from THEIR OWN JSON (rev6_seeds_crossed.json): collection median own / collection median shared, and median of per-landscape ratios")
for coll in ("RL-1", "RL-2"):
    L = S["per_landscape"][coll]; rr = []; mr = []
    for k in (4, 8, 16, 64):
        for n in (1, 3, 5):
            key = f"k{k}_n{n}"; sh = np.array([r["infl"][key]["shared"] for r in L]); ow = np.array([r["infl"][key]["own"] for r in L]); rr.append(np.median(ow) / np.median(sh)); mr.append(np.median(ow / sh))
            if coll == "RL-1" and n == 5: rr.pop(); mr.pop()
    log(f"{coll}: ratio of collection medians: {np.round(rr, 3).tolist()} -> {min(rr):.3f} to {max(rr):.3f};  median per-landscape ratio {min(mr):.3f} to {max(mr):.3f}")
    six = [f"k{k}_n{n}" for k in (4, 8, 16) for n in (3, 5) if not (coll == "RL-1" and n == 5)]
    log(f"   headline cells {six}: " + ", ".join(f"{np.median([r['infl'][key]['own'] for r in L]) / np.median([r['infl'][key]['shared'] for r in L]):.3f}" for key in six))
    if coll == "RL-1":
        key = "k8_n3"; sh = np.array([r["infl"][key]["shared"] for r in L]); ow = np.array([r["infl"][key]["own"] for r in L]); o = np.argsort(sh)
        log("   RL-1 k8_n3, the six landscapes around the median, shared -> own: " + "; ".join(f"{L[i]['name']} {sh[i]:.3f}->{ow[i]:.3f}" for i in o[18:24]))
    p = np.array([r["anova"]["p_perm"] for r in L]); log(f"   main permutation p < 0.05: {(p < 0.05).sum()} of {len(p)}; not significant: {[r['name'] for r in L if r['anova']['p_perm'] >= 0.05] if coll == 'RL-2' else '...'}")
F = json.load(open(c.SC + "/a5_f_RL-2.json")); T = {r["name"]: r for r in S["per_landscape"]["RL-2"]}
log("   RL-2 F here vs main: max |diff| %.4f; share max |diff| %.5f" % (max(abs(r["F"] - T[r["name"]]["anova"]["F_seed"]) for r in F), max(abs(r["share"] - T[r["name"]]["anova"]["seed_share_of_within"]) for r in F)))
U = json.load(open(c.ROOT + "/pilots/out/rev6_units.json"))["per_landscape"]
log("\n(e) THEIR JSON: share of searches with own SE exactly zero, per landscape, k16 n3: number of landscapes with share = 0 / > 0 / > 5% / > 50%")
for coll in ("RL-1", "RL-2"):
    z = np.array([r["cells"]["k16_n3"]["ii_zero_share"] for r in U[coll]]); log(f"   {coll}: {(z <= 0).sum()} / {(z > 0).sum()} / {(z > 0.05).sum()} / {(z > 0.5).sum()}; flagged: " + ", ".join(f"{r['name']} {r['cells']['k16_n3']['ii_zero_share']:.2f}" for r in U[coll] if r["cells"]["k16_n3"]["ii_zero_share"] > 0.05))
