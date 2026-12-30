"""Separate check: high-precision measured inflation on RL-2 (30,000 selection subsets, truth = all remaining seeds; draw of k exact) and formula (a) from 2,000
random halves, to size the Monte Carlo error of the report's RL-2 cells. Also: RL-2 cut to 10 seeds (5 disjoint groups) under RL-1's protocol; and a
delete-one-seed jackknife of the measured inflation and of log((a)/measured) on RL-1 (all six cells)."""
import itertools, json, math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
c.need_cache()
log = c.Log(c.SC + "/a5_rl2_precise.log"); KS = (4, 8, 16); NS = (3, 5); EK = {k: c.emax(k) for k in KS}
TP = {r["name"]: r for r in json.load(open(c.ROOT + "/pilots/out/rev6_predict.json"))["per_landscape"]["RL-2"]}

def meas_enum(Y, n, rng, tol, reps=2):
    """All n-subsets of the columns of Y; truth = remaining columns. Returns {k: mean d}."""
    S = Y.shape[1]; subs = np.array(list(itertools.combinations(range(S), n))); mask = np.zeros((len(subs), S), bool); np.put_along_axis(mask, subs, True, 1)
    X = (Y[None] * mask[:, None, :]).sum(2) / n; T = (Y[None] * ~mask[:, None, :]).sum(2) / (S - n)
    return {k: float(np.mean([c.exact_k(X, {"d": X - T}, [k], rng, tol)[k]["d"].mean() for _ in range(reps)])) for k in KS}

out = {"RL-2": [], "RL-2_10": [], "RL-1_jack": []}
for li, (name, env, Y) in enumerate(c.load("RL-2")):
    rng = np.random.default_rng([59, li]); C, S = Y.shape; tol = 1e-9 * np.ptp(Y); sd = c.pooled_sd(Y); r = {"name": name, "env": env}
    comp = [c.anova1(Y[:, rng.permutation(S)[:25]]) for _ in range(2000)]
    for n in NS:
        acc = {k: [] for k in KS}
        for _ in range(30):
            subs = np.argsort(rng.random((1000, S)), 1)[:, :n]; mask = np.zeros((1000, S), bool); np.put_along_axis(mask, subs, True, 1)
            X = (Y[None] * mask[:, None, :]).sum(2) / n; T = (Y[None] * ~mask[:, None, :]).sum(2) / (S - n); o = c.exact_k(X, {"d": X - T}, KS, rng, tol)
            for k in KS: acc[k].append(o[k]["d"].mean())
        for k in KS:
            b = np.array(acc[k]); r[f"m_k{k}_n{n}"] = float(b.mean() / sd); r[f"mse_k{k}_n{n}"] = float(b.std(ddof=1) / math.sqrt(len(b)) / sd); r[f"mb_k{k}_n{n}"] = (b / sd).tolist()
            r[f"a_k{k}_n{n}"] = float(np.mean([c.formula_a(msw, sb2, k, n, EK) for msw, msb, sb2 in comp]) / sd)
    out["RL-2"].append(r)
    # RL-2 cut to 10 seeds: 5 disjoint groups, RL-1's protocol (all subsets; formula from all 252 halves of the 10)
    g = {"name": name}; p = rng.permutation(S)
    for gi in range(5):
        Yg = Y[:, p[gi * 10:(gi + 1) * 10]]; sdg = c.pooled_sd(Yg); comp10 = [c.anova1(Yg[:, list(A)]) for A in itertools.combinations(range(10), 5)]
        for n in NS:
            m = meas_enum(Yg, n, rng, tol, 1)
            for k in KS: g.setdefault(f"m_k{k}_n{n}", []).append(m[k] / sdg if sdg > 0 else float("nan")); g.setdefault(f"a_k{k}_n{n}", []).append(float(np.mean([c.formula_a(msw, sb2, k, n, EK) for msw, msb, sb2 in comp10]) / sdg) if sdg > 0 else float("nan"))
    out["RL-2_10"].append(g); log(f"RL-2 {li:2d} {name:34s} m16_3 {r['m_k16_n3']:.4f} ({r['mse_k16_n3']:.4f}) main {TP[name]['cells']['k16_n3']['meas']:.4f} ({TP[name]['cells']['k16_n3']['meas_mcse']:.4f})  10-seed groups {np.round(g['m_k16_n3'], 3).tolist()}  t={c.time.time() - c.T0:.0f}s")
for li, (name, env, Y) in enumerate(c.load("RL-1")):
    rng = np.random.default_rng([60, li]); C, S = Y.shape; tol = 1e-9 * np.ptp(Y); r = {"name": name}
    for n in NS:
        full = meas_enum(Y, n, rng, tol, 4); msw, msb, sb2 = c.anova1(Y); loo = [meas_enum(np.delete(Y, i, 1), n, rng, tol, 4) for i in range(S)]; al = [c.anova1(np.delete(Y, i, 1)) for i in range(S)]
        for k in KS:
            th = np.array([x[k] for x in loo]); r[f"m_k{k}_n{n}"] = full[k]; r[f"jse_k{k}_n{n}"] = float(math.sqrt((S - 1) / S * ((th - th.mean()) ** 2).sum()))
            with np.errstate(divide="ignore", invalid="ignore"): lr = np.log(np.array([c.formula_a(a_[0], a_[2], k, n, EK) for a_ in al]) / th)
            r[f"jseL_k{k}_n{n}"] = float(math.sqrt((S - 1) / S * ((lr - lr.mean()) ** 2).sum())) if np.isfinite(lr).all() else float("nan"); r[f"L_k{k}_n{n}"] = float(math.log(c.formula_a(msw, sb2, k, n, EK) / full[k])) if full[k] > 0 else float("nan")
    out["RL-1_jack"].append(r)
log(f"RL-1 jackknife done t={c.time.time() - c.T0:.0f}s")
json.dump(out, open(c.SC + "/a5_rl2_precise.json", "w"))
rel = lambda a, m: np.median(np.abs(a - m) / m)
log("\nRL-2, cell | MAIN median rel err | HERE precise: median rel err (MC se from 30 batches), med(a)/med(meas) (MC se), within 20% | max over landscapes of |main - here| in main MC s.e. units; landscapes beyond 3 of main s.e.")
for k in KS:
    for n in NS:
        key = f"k{k}_n{n}"; R = out["RL-2"]; m = np.array([r[f"m_{key}"] for r in R]); a = np.array([r[f"a_{key}"] for r in R]); B = np.array([r[f"mb_{key}"] for r in R])
        tm = np.array([TP[r["name"]]["cells"][key]["meas"] for r in R]); ta = np.array([TP[r["name"]]["cells"][key]["a"] for r in R]); ts = np.array([TP[r["name"]]["cells"][key]["meas_mcse"] for r in R])
        br = np.array([rel(a, B[:, b]) for b in range(B.shape[1])]); bq = np.median(a) / np.median(B, 0); z = np.abs(tm - m) / np.sqrt(ts ** 2 + np.array([r[f"mse_{key}"] for r in R]) ** 2)
        log(f"{key:7s} | {rel(ta, tm) * 100:.1f}% | {rel(a, m) * 100:.1f}% ({br.std(ddof=1) / math.sqrt(30) * 100:.1f}; one batch of 1,000 subsets moves it by sd {br.std(ddof=1) * 100:.1f}), {np.median(a) / np.median(m):.3f} ({bq.std(ddof=1) / math.sqrt(30):.3f}), {(np.abs(a - m) / m <= 0.2).sum()} | max z {z.max():.1f}; beyond 3: {(z > 3).sum()};  sorted per-landscape rel err around the median (8th to 12th of 19), here: {np.round(np.sort(np.abs(a - m) / m)[7:12] * 100, 1).tolist()} main: {np.round(np.sort(np.abs(ta - tm) / tm)[7:12] * 100, 1).tolist()}")
log("\nRL-2 cut to 10 seeds per configuration (5 disjoint groups, RL-1's protocol): median over landscapes of the relative error of (a), per group; and the relative sd of the measured value between groups (direct noise of a 10-seed measurement)")
for k in KS:
    for n in NS:
        key = f"k{k}_n{n}"; G = out["RL-2_10"]; m = np.array([g[f"m_{key}"] for g in G]); a = np.array([g[f"a_{key}"] for g in G])
        log(f"{key:7s} rel err per group {[round(float(np.nanmedian(np.abs(a[:, i] - m[:, i]) / m[:, i]) * 100), 1) for i in range(5)]} mean {np.mean([np.nanmedian(np.abs(a[:, i] - m[:, i]) / m[:, i]) for i in range(5)]) * 100:.1f}% | relative sd of a 10-seed measurement: median over landscapes {np.nanmedian(m.std(1, ddof=1) / m.mean(1)) * 100:.1f}% | med(a)/med(meas) per group {[round(float(np.nanmedian(a[:, i]) / np.nanmedian(m[:, i])), 2) for i in range(5)]}")
log("\nRL-1 delete-one-seed jackknife (all 10 seeds; formula from all seeds): relative s.e. of the measured inflation; s.e. of log((a)/meas); landscapes with |log ratio| > 2 s.e.; noise share of the across-landscape variance of the log ratio")
for k in KS:
    for n in NS:
        key = f"k{k}_n{n}"; J = out["RL-1_jack"]; cv = np.array([r[f"jse_{key}"] / r[f"m_{key}"] for r in J]); sL = np.array([r[f"jseL_{key}"] for r in J]); Lr = np.array([r[f"L_{key}"] for r in J]); ok = np.isfinite(sL) & np.isfinite(Lr)
        log(f"{key:7s} rel s.e. of measured: median {np.median(cv) * 100:.1f}% (quartiles {np.percentile(cv, 25) * 100:.1f} to {np.percentile(cv, 75) * 100:.1f}; max {cv.max() * 100:.0f}%) | s.e. of log ratio median {np.nanmedian(sL):.3f} | |log ratio| median {np.nanmedian(np.abs(Lr)):.3f}; > 2 s.e. in {int((np.abs(Lr[ok]) > 2 * sL[ok]).sum())} of {int(ok.sum())} | noise variance share {np.mean(sL[ok] ** 2) / np.var(Lr[ok], ddof=1) * 100:.1f}% | off by > 25% and within 2 s.e.: {int(((np.abs(np.exp(Lr[ok]) - 1) > 0.25) & (np.abs(Lr[ok]) <= 2 * sL[ok])).sum())}")
log("done", round(c.time.time() - c.T0), "s")
