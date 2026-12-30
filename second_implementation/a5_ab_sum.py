"""Separate check: compare own re-derivation (a5_ab_*.json) with pilots/out/rev6_predict.json and rev6_units.json."""
import json, math, sys
import numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a5_core as c
floor = sys.argv[1] if len(sys.argv) > 1 else "all"
log = c.Log(c.SC + f"/a5_ab_sum_{floor}.log")
TP = json.load(open(c.ROOT + "/pilots/out/rev6_predict.json"))["per_landscape"]; TU = json.load(open(c.ROOT + "/pilots/out/rev6_units.json"))["per_landscape"]
for coll in ("RL-1", "RL-2"):
    M = json.load(open(c.SC + f"/a5_ab_{coll}_{floor}.json")); tp = {r["name"]: r for r in TP[coll]}; tu = {r["name"]: r for r in TU[coll]}
    assert [r["name"] for r in M] == [r["name"] for r in TP[coll]], "landscape lists differ"
    env = [r["env"] for r in M]; nL = len(M)
    log(f"\n===== {coll} ({nL} landscapes), floor={floor} =====")
    log("(a) cell | MAIN: med meas, med (a), med(a)/med(meas), median rel err, within 20% | HERE exact: same | HERE explicit search loop: med meas (MC se), median rel err (MC se), ratio (MC se) | max |here-main| per landscape: meas, a (seed SDs)")
    for k in (4, 8, 16):
        for n in (3, 5):
            key = f"k{k}_n{n}"; tm = np.array([tp[r["name"]]["cells"][key]["meas"] for r in M]); ta = np.array([tp[r["name"]]["cells"][key]["a"] for r in M])
            mm = np.array([r["exact"][key]["meas"] for r in M]); ma = np.array([r["a"][key] for r in M])
            rel = lambda a, m: np.median(np.abs(a - m) / m)
            s = f"{key:7s} | {np.median(tm):.3f} {np.median(ta):.3f} {np.median(ta) / np.median(tm):.2f} {rel(ta, tm) * 100:.0f}% {(np.abs(ta - tm) / tm <= 0.2).sum()} | {np.median(mm):.3f} {np.median(ma):.3f} {np.median(ma) / np.median(mm):.2f} {rel(ma, mm) * 100:.1f}% {(np.abs(ma - mm) / mm <= 0.2).sum()}"
            if key in M[0]["expl"]:
                B = np.array([r["expl"][key]["batches"] for r in M]); e = B.mean(1); nb = B.shape[1]
                bs_med = np.median(B, 0); bs_rel = np.array([rel(ma, B[:, b]) for b in range(nb)]); bs_rat = np.median(ma) / bs_med
                s += f" | {np.median(e):.3f} ({bs_med.std(ddof=1) / math.sqrt(nb):.3f}), {rel(ma, e) * 100:.1f}% ({bs_rel.std(ddof=1) / math.sqrt(nb) * 100:.1f}), {np.median(ma) / np.median(e):.2f} ({bs_rat.std(ddof=1) / math.sqrt(nb):.2f})"
            else: s += " | -"
            s += f" | {np.abs(mm - tm).max():.4f} {np.abs(ma - ta).max():.4f}"
            log(s)
    # ---------- (b)
    key = "k16_n3"; tm = np.array([tp[r["name"]]["cells"][key]["meas"] for r in M]); ta = np.array([tp[r["name"]]["cells"][key]["a"] for r in M]); tv = np.array([tp[r["name"]]["features"]["topq_var_ratio"] for r in M])
    mm = np.array([r["exact"][key]["meas"] for r in M]); ma = np.array([r["a"][key] for r in M]); mv = np.array([r["vr"] for r in M]); mvi = np.array([r["vr_insample"] for r in M])
    log(f"(b) Spearman of log((a)/measured) at k16 n3 with top-quarter variance ratio: MAIN (from main JSON) {spearmanr(tv, np.log(ta / tm))[0]:+.3f}; HERE {spearmanr(mv, np.log(ma / mm))[0]:+.3f}; here with the in-sample ratio {spearmanr(mvi, np.log(ma / mm))[0]:+.3f}; max |vr here - main| {np.abs(mv - tv).max():.3f}")
    rng = np.random.default_rng(1); lr = np.log(ma / mm); bs = []; ue = sorted(set(env)); g = [np.flatnonzero(np.array(env) == u) for u in ue]
    for _ in range(4000):
        ii = np.concatenate([g[i] for i in rng.integers(0, len(ue), len(ue))]); bs.append(spearmanr(mv[ii], lr[ii])[0])
    log(f"    bootstrap (environments resampled) 95% interval of own rho: [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
    for kk in ("k4_n3", "k4_n5", "k8_n3", "k8_n5", "k16_n5"):
        log(f"    rho at other cells ({kk}): {spearmanr(mv, np.log(np.array([r['a'][kk] for r in M]) / np.array([r['exact'][kk]['meas'] for r in M])))[0]:+.2f}")
    bad = np.abs(ma / mm - 1) > 0.25; log(f"    off by >25% at k16 n3: here {bad.sum()} of {nL} (over {(ma > mm)[bad].sum()}, under {(ma < mm)[bad].sum()}); range of (a)/meas {np.min(ma / mm):.2f} to {np.max(ma / mm):.2f}; main {(np.abs(ta / tm - 1) > 0.25).sum()}")
    lo = mv < 0.5; hi = mv > 2; log(f"    vr < 0.5: n={lo.sum()} median (a)/meas {np.median((ma / mm)[lo]):.2f};  vr > 2: n={hi.sum()} median {np.median((ma / mm)[hi]):.2f}")
    # ---------- (e)
    log("(e) unit (ii): E[d]/E[own SE], median over landscapes | MAIN | HERE exact | HERE explicit (MC se of median) || landscapes with own SE = 0 in > 5% of searches: MAIN, HERE exact, HERE explicit")
    for k in (4, 8, 16):
        for n in (3, 5):
            key = f"k{k}_n{n}"; ti = np.array([tu[r["name"]]["cells"][key]["ii_ratio_of_means"] for r in M]); tz = np.array([tu[r["name"]]["cells"][key]["ii_zero_share"] for r in M])
            mi = np.array([r["exact"][key]["ii"] for r in M]); mz = np.array([r["exact"][key]["zero"] for r in M])
            s = f"{key:7s} | {np.nanmedian(ti):.3f} | {np.nanmedian(mi):.3f}"
            if key in M[0]["expl"]:
                B = np.array([r["expl"][key]["ii_batches"] for r in M]); ei = np.array([r["expl"][key]["ii"] for r in M]); ez = np.array([r["expl"][key]["zero"] for r in M]); bm = np.nanmedian(B, 0)
                s += f" | {np.nanmedian(ei):.3f} ({bm.std(ddof=1) / math.sqrt(len(bm)):.3f}) || {(tz > 0.05).sum()}, {(mz > 0.05).sum()}, {(ez > 0.05).sum()}"
            else: s += f" | - || {(tz > 0.05).sum()}, {(mz > 0.05).sum()}, -"
            s += f"   [zero share > 0 in {(mz > 0).sum()} landscapes; > 1%: {(mz > 0.01).sum()}; > 25%: {(mz > 0.25).sum()}; > 50%: {(mz > 0.5).sum()}]  max |ii here - main| over unflagged {np.nanmax(np.abs(mi - ti)[mz <= 0.05]):.3f}"
            log(s)
    # ---------- (d)
    log("(d) practical case, share of single searches whose own-table prediction is within a factor 2 of the landscape's measured inflation: median over landscapes | MAIN | HERE explicit (MC se of the median landscape's share) | here without landscapes flagged in (e)")
    for key in M[0]["prac"]:
        tw = np.array([tp[r["name"]]["practical"][key]["share_within_factor_2"] for r in M]); mw = np.array([r["prac"][key]["within2"] for r in M]); ms = np.array([r["prac"][key]["within2_mcse"] for r in M]); mz = np.array([r["exact"][key]["zero"] for r in M])
        log(f"{key:7s} | {np.median(tw) * 100:.1f}% | {np.median(mw) * 100:.1f}% ({np.median(ms) * 100:.1f}) | {np.median(mw[mz <= 0.05]) * 100:.1f}% (n={int((mz <= 0.05).sum())})   range over landscapes here {mw.min() * 100:.0f}% to {mw.max() * 100:.0f}%; mean-prediction/measured medians: main {np.median([tp[r['name']]['practical'][key]['p1_mean'] for r in M]):.3f} here {np.median([r['prac'][key]['p1_mean'] for r in M]):.3f}")
