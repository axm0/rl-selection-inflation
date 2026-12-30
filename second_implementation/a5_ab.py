"""Separate check, statements (a), (b), (d), (e): separate re-derivation.
Measured inflation = E[winner's mean on n selection seeds - winner's mean on held-out seeds].
 Identity used: with shared seeds, E over (selection n-subset of A, truth half B) equals E over selection n-subsets of ALL seeds with truth =
 the mean of all remaining S - n seeds (linear in the truth seeds; the winner depends on the selection seeds only). Checked numerically below.
 EXACT : draw of k integrated with own order-statistic weights.   EXPLICIT : real search loop, random k-subsets, B batches -> MC s.e.
Formula (a): inputs from a half A of the seeds only (RL-1 all 252 halves, RL-2 240 random), averaged over halves, as the main script.
Usage: a5_ab.py <RL-1|RL-2> [floor all|fin]"""
import itertools, json, math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
c.need_cache()
coll = sys.argv[1]; floor = sys.argv[2] if len(sys.argv) > 2 else "all"; tag = f"{coll}_{floor}"
log = c.Log(c.SC + f"/a5_ab_{tag}.log"); KS = (4, 8, 16); NS = (3, 5); EXPL = ((4, 3), (16, 3), (8, 5), (16, 5)); NBATCH = 8
EK = {k: c.emax(k) for k in (4, 8, 16, 64)}; log("e_k", EK)
L = c.load(coll, floor); res = []
for li, (name, env, Y) in enumerate(L):
    rng = np.random.default_rng([5, li, coll == "RL-2"]); C, S = Y.shape; nA = S // 2; tol = 1e-9 * np.ptp(Y); sd = c.pooled_sd(Y); r = {"name": name, "env": env, "sd": sd, "exact": {}, "expl": {}, "a": {}, "units": {}, "prac": {}}
    # ---- formula (a), inputs from halves
    halves = [np.array(A) for A in itertools.combinations(range(S), nA)] if coll == "RL-1" else [rng.permutation(S)[:nA] for _ in range(240)]
    comp = [c.anova1(Y[:, A]) for A in halves]
    for k in KS:
        for n in NS: r["a"][f"k{k}_n{n}"] = float(np.mean([c.formula_a(msw, sb2, k, n, EK) for msw, msb, sb2 in comp])) / sd
    msw, msb, sb2 = c.anova1(Y); r["icc_all"] = sb2 / (sb2 + msw) if sb2 + msw > 0 else float("nan")
    for k in KS:
        for n in NS: r["a"][f"all_k{k}_n{n}"] = c.formula_a(msw, sb2, k, n, EK) / sd
    # ---- top-quarter variance ratio (main definition: quarter chosen on a random half of the seeds, variances from the other half; 40 halvings)
    vr = []
    for _ in range(200):
        p = rng.permutation(S); P, Q = p[:S // 2], p[S // 2:]; tq = np.argsort(-Y[:, P].mean(1))[:C // 4]; vq = Y[:, Q].var(1, ddof=1); vr.append(vq[tq].mean() / vq.mean() if vq.mean() > 0 else np.nan)
    r["vr"] = float(np.nanmean(vr)); v = Y.var(1, ddof=1); r["vr_insample"] = float(v[np.argsort(-Y.mean(1))[:C // 4]].mean() / v.mean())
    for n in NS:
        # ---- selection subsets
        if coll == "RL-1": subs = np.array(list(itertools.combinations(range(S), n))); reps = 4
        else: subs = np.argsort(rng.random((4000, S)), 1)[:, :n]; reps = 1
        mask = np.zeros((len(subs), S), bool); np.put_along_axis(mask, subs, True, 1)
        X = (Y[None] * mask[:, None, :]).sum(2) / n; T = (Y[None] * ~mask[:, None, :]).sum(2) / (S - n); d = X - T
        Ys = Y[:, subs].transpose(1, 0, 2); se = Ys.std(2, ddof=1) / math.sqrt(n); zero = (se <= tol).astype(float)
        acc = {k: {a: [] for a in ("d", "se", "zero")} for k in KS}
        for _ in range(reps):
            o = c.exact_k(X, {"d": d, "se": se, "zero": zero}, KS, rng, tol)
            for k in KS:
                for a in acc[k]: acc[k][a].append(o[k][a])
        for k in KS:
            dd = np.concatenate(acc[k]["d"]); nb = reps if coll == "RL-1" else 20; bt = np.array([x.mean() for x in np.array_split(dd, nb)])
            ee = np.concatenate(acc[k]["se"]); zz = np.concatenate(acc[k]["zero"])
            r["exact"][f"k{k}_n{n}"] = {"meas": float(dd.mean() / sd), "mcse": float(bt.std(ddof=1) / math.sqrt(nb) / sd), "ii": float(dd.mean() / ee.mean()) if ee.mean() > 0 else float("nan"), "zero": float(zz.mean())}
        # ---- explicit search loop
        for (k, n2) in EXPL:
            if n2 != n: continue
            bm = {a: [] for a in ("d", "se", "zero", "in2", "F1")}
            for b in range(NBATCH):
                if coll == "RL-1": rows = np.arange(len(subs)); M = 500
                else: rows = rng.integers(0, len(subs), 1000); M = 60
                out, nv, w, ok, idx = c.explicit_k(X[rows], {"d": d[rows], "se": se[rows], "zero": zero[rows]}, k, M, rng, tol)
                for a in ("d", "se", "zero"): bm[a].append(out[a] / nv)
                # practical case: prediction from the search's own k x n table
                tab = Y[idx[:, :, :, None], subs[rows][:, None, None, :]]                                   # (R, M, k, n)
                mk = tab.mean(3); mswk = tab.var(3, ddof=1).mean(2); msbk = n * mk.var(2, ddof=1)
                with np.errstate(divide="ignore", invalid="ignore"): p1 = np.where(mswk > 0, EK[k] * mswk / np.sqrt(n * np.maximum(msbk, mswk)), 0.0)
                bm["in2"].append((p1[ok], None)); bm["F1"].append(float((msbk <= mswk)[ok].mean()))
            dm = np.array(bm["d"]); meas = float(dm.mean())
            p1 = np.concatenate([x[0] for x in bm["in2"]]); rat = p1 / meas if meas > 0 else np.full(len(p1), np.nan)
            shares = [float(((x[0] / meas > 0.5) & (x[0] / meas < 2)).mean()) if meas > 0 else 0.0 for x in bm["in2"]]
            r["expl"][f"k{k}_n{n}"] = {"meas": meas / sd, "mcse": float(dm.std(ddof=1) / math.sqrt(NBATCH) / sd), "batches": (dm / sd).tolist(),
                                       "ii": float(np.mean(bm["d"]) / np.mean(bm["se"])) if np.mean(bm["se"]) > 0 else float("nan"), "ii_batches": [x / y if y > 0 else float("nan") for x, y in zip(bm["d"], bm["se"])], "zero": float(np.mean(bm["zero"])), "zero_batches": bm["zero"]}
            r["prac"][f"k{k}_n{n}"] = {"p1_mean": float(p1.mean() / sd), "within2": float(np.mean(shares)), "within2_mcse": float(np.std(shares, ddof=1) / math.sqrt(NBATCH)), "med_ratio": float(np.nanmedian(rat)) if meas > 0 else float("nan"), "F_below_1": float(np.mean(bm["F1"]))}
    if li == 0:      # identity check on the first landscape: protocol with truth = a half B against truth = all remaining seeds
        n = 3; k = 16
        if coll == "RL-1":
            tot = []; 
            for B in itertools.combinations(range(S), S - nA):
                A = [x for x in range(S) if x not in B]; sub = np.array(list(itertools.combinations(A, n))); Xp = Y[:, sub].mean(2).T; Tp = np.tile(Y[:, list(B)].mean(1), (len(sub), 1))
                tot.append(np.mean([c.exact_k(Xp, {"d": Xp - Tp}, [k], rng, tol)[k]["d"].mean() for _ in range(2)]))
            log(f"identity check {name} k16 n3: protocol (A/B halves, all 252 x 10) {np.mean(tot) / sd:.5f}  vs  all-remaining-seeds truth {r['exact']['k16_n3']['meas']:.5f}")
        else:
            p = np.argsort(rng.random((4000, S)), 1); Xp = Y[:, p[:, :n]].mean(2).T; Tp = Y[:, p[:, nA:]].mean(2).T; dd = c.exact_k(Xp, {"d": Xp - Tp}, [k], rng, tol)[k]["d"]
            log(f"identity check {name} k16 n3: protocol (truth = 25 seeds) {dd.mean() / sd:.4f} (se {dd.std(ddof=1) / math.sqrt(len(dd)) / sd:.4f})  vs  all-remaining-seeds truth {r['exact']['k16_n3']['meas']:.4f} (se {r['exact']['k16_n3']['mcse']:.4f})")
    res.append(r); log(f"{li:2d} {name:36s} meas16_3 exact {r['exact']['k16_n3']['meas']:.4f} expl {r['expl']['k16_n3']['meas']:.4f} ({r['expl']['k16_n3']['mcse']:.4f})  a {r['a']['k16_n3']:.4f}  vr {r['vr']:.2f}  ii {r['exact']['k16_n3']['ii']:.3f} zero {r['exact']['k16_n3']['zero']:.3f}  within2 {r['prac']['k16_n3']['within2']:.3f}  t={c.time.time() - c.T0:.0f}s")
json.dump(res, open(c.SC + f"/a5_ab_{tag}.json", "w"), indent=1)
log("done", round(c.time.time() - c.T0), "s")
