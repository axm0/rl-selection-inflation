"""Separate check: summaries of a5_half_*.json. See a5_half.py for definitions."""
import json, math, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
log = c.Log(c.SC + "/a5_half_sum.log")
for coll in ("RL-1", "RL-2"):
    H = json.load(open(c.SC + f"/a5_half_{coll}.json")); M = {r["name"]: r for r in json.load(open(c.SC + f"/a5_ab_{coll}_all.json"))}; nL = len(H); NS = (3,) if coll == "RL-1" else (3, 5)
    log(f"\n===== {coll}: {nL} landscapes, {len(H[0]['vr'])} halvings, halves of {5 if coll == 'RL-1' else 25} seeds =====")
    log("A. The audited design re-run (prediction inputs = the half the selection seeds come from; values averaged over halvings first, as the report): median over landscapes of |pred - mx| / mx")
    log("B. Per halving, medians over landscapes then mean over halvings (sd over halvings): in-sample |pred_h - mx_h| / mx_h ; out-of-sample |pred_h - m_other| / m_other ; replicate floor |m_1 - m_2| / mean(m_1, m_2)")
    for n in NS:
        for k in (4, 8, 16):
            key = f"k{k}_n{n}"; g = lambda q: np.array([r[f"{q}_{key}"] for r in H])        # (L, NH, 2)
            m, mx = g("m"), g("mx"); s = f"{key:7s}"
            A = "  A:"
            for q in ("a", "d", "d2"):
                p = g(q); A += f" ({q}) {np.median(np.abs(p.mean((1, 2)) - mx.mean((1, 2))) / mx.mean((1, 2))) * 100:.1f}% [signed {np.median(p.mean((1, 2)) / mx.mean((1, 2)) - 1) * 100:+.0f}%]"
            B = "  B:"
            for q in ("a", "d", "d2"):
                p = g(q)
                with np.errstate(divide="ignore", invalid="ignore"):
                    ins = np.nanmedian(np.abs(p - mx) / np.abs(mx), 0).mean(1); out = np.nanmedian(np.abs(p - m[:, :, ::-1]) / np.abs(m[:, :, ::-1]), 0).mean(1)
                B += f" ({q}) in {ins.mean() * 100:.1f}% ({ins.std(ddof=1) * 100:.1f}) out {out.mean() * 100:.1f}% ({out.std(ddof=1) * 100:.1f});"
            with np.errstate(divide="ignore", invalid="ignore"): fl = np.nanmedian(np.abs(m[:, :, 0] - m[:, :, 1]) / np.abs(m.mean(2)), 0)
            B += f" floor {fl.mean() * 100:.1f}% ({fl.std(ddof=1) * 100:.1f})"
            log(s + A); log(" " * 7 + B)
    log("C. Estimation noise of the full-data measurement and of log((a)/measured), by the half-sample rule var(full) ~ mean over halvings of (x_1 - x_2)^2 / 4 (an upper bound for a U-statistic; see report)")
    for n in NS:
        for k in (4, 8, 16):
            key = f"k{k}_n{n}"; m = np.array([r[f"m_{key}"] for r in H]); a = np.array([r[f"a_{key}"] for r in H])
            full_m = np.array([M[r["name"]]["exact"][key]["meas"] for r in H]); full_a = np.array([M[r["name"]]["a"][key] for r in H]); Lr = np.log(full_a / full_m)
            se_m = np.sqrt(((m[:, :, 0] - m[:, :, 1]) ** 2).mean(1) / 4); ok = (m > 0).all((1, 2)) & (a > 0).all((1, 2))
            with np.errstate(divide="ignore", invalid="ignore"): lr = np.log(a / m); se_L = np.sqrt(np.nanmean((lr[:, :, 0] - lr[:, :, 1]) ** 2, 1) / 4)
            cv = se_m / full_m; okL = np.isfinite(se_L)
            sig = (np.abs(Lr) > 2 * se_L) & okL; vL = np.var(Lr[okL], ddof=1); noise = np.mean(se_L[okL] ** 2)
            bad = np.abs(full_a / full_m - 1) > 0.25
            log(f"{key:7s}  relative s.e. of the measured inflation: median {np.median(cv) * 100:.1f}% (quartiles {np.percentile(cv, 25) * 100:.1f} to {np.percentile(cv, 75) * 100:.1f}, max {cv.max() * 100:.0f}%) | s.e. of log((a)/meas): median {np.nanmedian(se_L):.3f} (max {np.nanmax(se_L):.2f}; {int((~okL).sum())} landscapes without a finite value) | "
                f"median |log((a)/meas)| {np.median(np.abs(Lr)):.3f}; landscapes with |log ratio| > 2 s.e.: {int(sig.sum())} of {int(okL.sum())}; of those off by > 25%: {int((sig & bad).sum())} of {int((bad & okL).sum())} | variance of log ratio across landscapes {vL:.3f}, mean noise variance {noise:.4f} = {noise / vL * 100:.1f}% "
                f"| median relative error if every landscape's measured value moved by one s.e. of noise only: {np.median(0.6745 * cv) * 100:.1f}%")
    # (b) with disjoint seeds
    key = "k16_n3"; vr = np.array([r["vr"] for r in H]); m = np.array([r[f"m_{key}"] for r in H]); a = np.array([r[f"a_{key}"] for r in H]); rh = []; rs = []
    for h in range(vr.shape[1]):
        for s in (0, 1):
            with np.errstate(divide="ignore", invalid="ignore"): y = np.log(a[:, h, 1 - s] / m[:, h, 1 - s]); y2 = np.log(a[:, h, s] / m[:, h, s])
            ok = np.isfinite(y) & np.isfinite(vr[:, h, s]); rh.append(spearmanr(vr[ok, h, s], y[ok])[0]); ok2 = np.isfinite(y2) & np.isfinite(vr[:, h, s]); rs.append(spearmanr(vr[ok2, h, s], y2[ok2])[0])
    log(f"D. (b) Spearman of log((a)/meas) at k16 n3 with the top-quarter variance ratio, per halving: ratio from one half, formula and measurement from the OTHER half (no run shared): mean {np.mean(rh):+.3f} (sd over halvings {np.std(rh, ddof=1):.3f}, range {np.min(rh):+.2f} to {np.max(rh):+.2f}); all three from the same half: {np.mean(rs):+.3f} (sd {np.std(rs, ddof=1):.3f})")
