"""Does the top-quarter variance ratio predict the formula's error out of sample?

Run:  python -I -B pilots/rev7_gap7.py
Reads pilots/out/rev7_inflation_rl12.json and .npz (written by rev7_inflation.py); writes pilots/out/rev7_gap7.log and
pilots/out/rev7_gap7.json. One process, seconds.

Per landscape l and cell (k, n), from rev7_inflation.py:
  meas_l        measured inflation (selection subsets of all seeds, truth = all other seeds);
  F_l           the formula, mean over splits of the value computed from a half A of the seeds;
  vr_l          the top-quarter variance ratio computed from the same half A alone (cross-fitted inside A), mean over
                splits: NO truth seed and no seed of the half B enters a split's value;
  vr_all_l      the original variance ratio (random halves of all seeds: uses the truth seeds), for comparison;
  per split s:  F_A[s], vr_A[s] from A and meas_B[s] measured entirely inside B (three-way disjoint).
Error of the formula: y = log(F / meas) (positive = over-prediction). Predictor: x = log(max(vr, VR_FLOOR)).

G7.1  Association, every cell: Spearman rank correlation of y with x across landscapes, 95% interval with environments
      resampled; for vr_all (the original statistic) and for vr_A (no truth seeds). Strict version: per split, the
      correlation between vr_A[s] and F_A[s] / meas_B[s] across the landscapes with meas_B[s] > 0; mean and SD over splits.
G7.2  Out of sample within a collection: environments are split at random into two halves (N_HALF splits); the line
      y = a + b x is fitted by least squares on the landscapes of one half and used on the other half:
      corrected prediction = F exp(-(a + b x)). Reported for the test half: median relative error |pred - meas| / meas
      of (i) the formula, (ii) the formula with the level correction only (a fitted without x), (iii) the formula
      corrected with the variance ratio; mean over the N_HALF splits [2.5th, 97.5th percentile over splits]; share of
      splits in which (iii) beats (i) and (ii); out-of-sample Spearman between a + b x and y.
G7.3  Across collections: fitted on all landscapes of one collection, tested on the other; the same three errors, with
      95% intervals from resampling the environments of both collections (B_X resamples) for the differences.
G7.4  Strict, per split (seeds AND landscapes disjoint): G7.2 and G7.3 repeated with x = vr_A[s], y = log(F_A[s] /
      meas_B[s]) of a single split (the practitioner's case: inputs from one sweep, inflation measured on other seeds),
      landscapes with meas_B[s] <= 0 left out; averaged over splits and half-splits.
Fixed before any result of this script was seen: VR_FLOOR = 0.05, least squares on logs, the three errors, the cells.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, math, sys
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev7_gap7"; SRC = "pilots/out/rev7_inflation_rl12"; KS = (4, 8, 16, 64); NS = (1, 2, 3, 4, 5); VR_FLOOR = 0.05; N_HALF = 2000; B_X = 2000; N_STRICT = 60


def lsq(x, y, use_x=True):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3: return float("nan"), 0.0
    if not use_x or np.ptp(x[ok]) == 0: return float(y[ok].mean()), 0.0
    b, a = np.polyfit(x[ok], y[ok], 1); return float(a), float(b)


def med_rel(pred, meas):
    ok = np.isfinite(pred) & np.isfinite(meas) & (meas > 0)
    return float(np.median(np.abs(pred[ok] - meas[ok]) / meas[ok])) if ok.sum() else float("nan")


def three_errors(xf, yf, xt, yt, Ft, mt):
    """fit on (xf, yf); test errors on (xt, Ft, mt): formula, level-corrected, variance-ratio-corrected; out-of-sample Spearman."""
    a0, _ = lsq(xf, yf, False); a, b = lsq(xf, yf, True)
    e = (med_rel(Ft, mt), med_rel(Ft * math.exp(-a0), mt), med_rel(Ft * np.exp(-(a + b * xt)), mt))
    ok = np.isfinite(xt) & np.isfinite(yt); rho = stats.spearmanr(a + b * xt[ok], yt[ok])[0] if ok.sum() > 3 and b != 0 else float("nan")
    return e + (float(rho), a, b)


def halves(env, rng):
    u = sorted(set(env)); p = rng.permutation(len(u)); fit = {u[i] for i in p[: len(u) // 2]}; m = np.array([e in fit for e in env]); return m, ~m


def main():
    log = c6.Log(OUT + ".log"); J = json.load(open(SRC + ".json")); Z = np.load(SRC + ".npz"); rng = np.random.default_rng(770); SUM = {}
    D = {}
    for coll in ("RL-1", "RL-2"):
        L = J["per_landscape"][coll]; env = np.array([r["env"] for r in L])
        cell = lambda a: np.array([[[r["cells"].get(f"k{k}_n{n}", {}).get(a, np.nan) for n in NS] for k in KS] for r in L], float)
        D[coll] = {"env": env, "meas": cell("meas"), "F": cell("formula"), "vrA": np.array([r["vr_A_mean"] for r in L]), "vrall": np.array([r["vr_all"] for r in L]),
                   "FA": np.stack([Z[f"{coll}|{r['name']}|FA"] for r in L]), "MB": np.stack([Z[f"{coll}|{r['name']}|MB"] for r in L]), "VR": np.stack([Z[f"{coll}|{r['name']}|VR"] for r in L]), "names": [r["name"] for r in L]}
    lx = lambda v: np.log(np.maximum(v, VR_FLOOR))
    log(f"rev7_gap7.py: VR_FLOOR {VR_FLOOR}, N_HALF {N_HALF}, B_X {B_X}, N_STRICT {N_STRICT}")
    for coll, d in D.items():
        log(f"{coll}: variance ratio from model-input halves (no truth seeds), median over landscapes {np.nanmedian(d['vrA']):.2f}, quartiles {np.nanpercentile(d['vrA'], 25):.2f} to {np.nanpercentile(d['vrA'], 75):.2f}, landscapes below the floor {int((d['vrA'] < VR_FLOOR).sum())}; "
            f"the original (all seeds) median {np.nanmedian(d['vrall']):.2f}; Spearman between the two {stats.spearmanr(d['vrA'], d['vrall'])[0]:.3f}; splits per landscape {d['VR'].shape[1]}")
    # ------------------------------------------------------------------ G7.1
    log("\n## G7.1 Rank correlation across landscapes between log(formula / measured) and the top-quarter variance ratio, every cell [95% interval, environments resampled]. 'all seeds' = the original ratio (uses truth seeds); 'input half' = ratio from the model-input half only; 'strict' = per split, ratio and formula from A, measurement inside B: mean (SD over splits; median number of landscapes with a positive measurement).\n")
    rows = []
    for ki, k in enumerate(KS):
        for ni, n in enumerate(NS):
            row = [f"best of {k}", n]
            for coll, d in D.items():
                y = np.log(d["F"][:, ki, ni] / d["meas"][:, ki, ni])
                for tag, x in (("all", lx(d["vrall"])), ("inputhalf", lx(d["vrA"]))):
                    def st(idx, x=x, y=y):
                        ok = np.isfinite(x[idx]) & np.isfinite(y[idx]); return stats.spearmanr(x[idx][ok], y[idx][ok])[0] if ok.sum() > 3 else np.nan
                    cl = d["env"]; uniq = sorted(set(cl)); groups = [np.flatnonzero(cl == u) for u in uniq]; rb = np.random.default_rng(71); bs = [st(np.concatenate([groups[i] for i in rb.integers(0, len(uniq), len(uniq))])) for _ in range(2000)]
                    p = st(np.arange(len(y))); lo, hi = np.nanpercentile(bs, [2.5, 97.5]); SUM[f"G7.1|{coll}|k{k}_n{n}|{tag}"] = [float(p), float(lo), float(hi)]; row.append(f"{p:+.2f} [{lo:+.2f}, {hi:+.2f}]")
                rs, nn = [], []
                for s in range(d["VR"].shape[1]):
                    mb = d["MB"][:, s, ki, ni]; fa = d["FA"][:, s, ki, ni]; ok = np.isfinite(mb) & (mb > 0) & (fa > 0) & np.isfinite(d["VR"][:, s])
                    if ok.sum() > 5: rs.append(stats.spearmanr(d["VR"][ok, s], fa[ok] / mb[ok])[0]); nn.append(ok.sum())
                if rs: SUM[f"G7.1|{coll}|k{k}_n{n}|strict"] = [float(np.mean(rs)), float(np.std(rs, ddof=1)), float(np.median(nn))]; row.append(f"{np.mean(rs):+.2f} ({np.std(rs, ddof=1):.2f}; {np.median(nn):.0f})")
                else: row.append("n/a")
            rows.append(row)
    c6.md(log, ["Search", "Seeds", "RL-1 all seeds", "RL-1 input half", "RL-1 strict", "RL-2 all seeds", "RL-2 input half", "RL-2 strict"], rows)
    # ------------------------------------------------------------------ G7.2
    log(f"\n## G7.2 Out of sample within a collection: fitted on half of the environments, tested on the other half ({N_HALF} random halvings). Median relative error on the test half, mean over halvings [2.5th, 97.5th percentile over halvings]: formula / level correction only / variance-ratio correction; share of halvings in which the variance-ratio correction beats the formula / beats the level correction; out-of-sample Spearman of predicted against actual log error; fitted slope b (mean).\n")
    rows = []
    for ki, k in enumerate(KS):
        for ni, n in enumerate(NS):
            row = [f"best of {k}", n]
            for coll, d in D.items():
                F = d["F"][:, ki, ni]; m = d["meas"][:, ki, ni]; x = lx(d["vrA"]); y = np.log(F / m); E = []
                for _ in range(N_HALF):
                    f, t = halves(d["env"], rng); E.append(three_errors(x[f], y[f], x[t], y[t], F[t], m[t]))
                E = np.array(E); q = lambda j: (float(np.nanmean(E[:, j])), float(np.nanpercentile(E[:, j], 2.5)), float(np.nanpercentile(E[:, j], 97.5)))
                S_ = {"formula": q(0), "level": q(1), "vr": q(2), "share_vr_beats_formula": float(np.mean(E[:, 2] < E[:, 0])), "share_vr_beats_level": float(np.mean(E[:, 2] < E[:, 1])), "oos_spearman": q(3), "slope": q(5),
                      "diff_vr_minus_formula": [float(np.mean(E[:, 2] - E[:, 0])), float(np.percentile(E[:, 2] - E[:, 0], 2.5)), float(np.percentile(E[:, 2] - E[:, 0], 97.5))],
                      "diff_vr_minus_level": [float(np.mean(E[:, 2] - E[:, 1])), float(np.percentile(E[:, 2] - E[:, 1], 2.5)), float(np.percentile(E[:, 2] - E[:, 1], 97.5))]}
                SUM[f"G7.2|{coll}|k{k}_n{n}"] = S_
                row += [f"{q(0)[0] * 100:.0f}% / {q(1)[0] * 100:.0f}% / {q(2)[0] * 100:.0f}% [{q(2)[1] * 100:.0f}, {q(2)[2] * 100:.0f}]", f"{S_['share_vr_beats_formula']:.2f} / {S_['share_vr_beats_level']:.2f}", f"{q(3)[0]:+.2f} [{q(3)[1]:+.2f}, {q(3)[2]:+.2f}]", f"{q(5)[0]:+.2f}"]
            rows.append(row)
    c6.md(log, ["Search", "Seeds"] + [f"{c}: {a}" for c in D for a in ("error: formula / level / variance ratio [spread]", "ratio beats formula / level", "out-of-sample Spearman", "slope")], rows)
    # ------------------------------------------------------------------ G7.3
    log(f"\n## G7.3 Across collections: fitted on one collection, tested on the other. Median relative error on the test collection: formula / level correction only / variance-ratio correction; differences with 95% intervals (environments of both collections resampled, {B_X} resamples): ratio-corrected minus formula, ratio-corrected minus level-corrected; out-of-sample Spearman; fitted (a, b).\n")
    rows = []
    for ki, k in enumerate(KS):
        for ni, n in enumerate(NS):
            row = [f"best of {k}", n]
            for fit, test in (("RL-1", "RL-2"), ("RL-2", "RL-1")):
                df, dt = D[fit], D[test]; xf = lx(df["vrA"]); yf = np.log(df["F"][:, ki, ni] / df["meas"][:, ki, ni]); xt = lx(dt["vrA"]); Ft = dt["F"][:, ki, ni]; mt = dt["meas"][:, ki, ni]; yt = np.log(Ft / mt)
                e = three_errors(xf, yf, xt, yt, Ft, mt); bs = []
                gf = [np.flatnonzero(df["env"] == u) for u in sorted(set(df["env"]))]; gt = [np.flatnonzero(dt["env"] == u) for u in sorted(set(dt["env"]))]
                for _ in range(B_X):
                    i = np.concatenate([gf[j] for j in rng.integers(0, len(gf), len(gf))]); j = np.concatenate([gt[q_] for q_ in rng.integers(0, len(gt), len(gt))]); bs.append(three_errors(xf[i], yf[i], xt[j], yt[j], Ft[j], mt[j])[:3])
                bs = np.array(bs); d1 = np.nanpercentile(bs[:, 2] - bs[:, 0], [2.5, 97.5]); d2 = np.nanpercentile(bs[:, 2] - bs[:, 1], [2.5, 97.5])
                SUM[f"G7.3|{fit}->{test}|k{k}_n{n}"] = {"formula": e[0], "level": e[1], "vr": e[2], "oos_spearman": e[3], "a": e[4], "b": e[5], "vr_minus_formula": [e[2] - e[0], float(d1[0]), float(d1[1])], "vr_minus_level": [e[2] - e[1], float(d2[0]), float(d2[1])]}
                row += [f"{e[0] * 100:.0f}% / {e[1] * 100:.0f}% / {e[2] * 100:.0f}%", f"{(e[2] - e[0]) * 100:+.0f} [{d1[0] * 100:+.0f}, {d1[1] * 100:+.0f}]; {(e[2] - e[1]) * 100:+.0f} [{d2[0] * 100:+.0f}, {d2[1] * 100:+.0f}]", f"{e[3]:+.2f}", f"({e[4]:+.2f}, {e[5]:+.2f})"]
            rows.append(row)
    c6.md(log, ["Search", "Seeds"] + [f"{a}: {b}" for a in ("fit RL-1, test RL-2", "fit RL-2, test RL-1") for b in ("error: formula / level / ratio", "differences in points [95%]", "Spearman", "(a, b)")], rows)
    # ------------------------------------------------------------------ G7.4 strict
    log(f"\n## G7.4 Strict version (one seed split at a time: ratio and formula from the half A, inflation measured inside the half B; {N_STRICT} seed splits x 40 environment halvings; RL-1: n <= 4). Median relative error on the test landscapes, mean over splits and halvings: formula / level / variance ratio; share of (split, halving) pairs in which the ratio correction beats the formula / the level correction. Then across collections (fit on one collection's split, test on the other's): the same three errors, mean over pairs of splits.\n")
    rows = []
    for ki, k in enumerate(KS):
        for ni, n in enumerate(NS):
            row = [f"best of {k}", n]; cache = {}
            for coll, d in D.items():
                E = []; ss = rng.choice(d["VR"].shape[1], min(N_STRICT, d["VR"].shape[1]), replace=False); cache[coll] = []
                for s in ss:
                    F = d["FA"][:, s, ki, ni]; m = d["MB"][:, s, ki, ni]; x = lx(d["VR"][:, s]); ok = np.isfinite(m) & (m > 0) & (F > 0) & np.isfinite(x)
                    if ok.sum() < 10: continue
                    y = np.full(len(F), np.nan); y[ok] = np.log(F[ok] / m[ok]); mm = np.where(ok, m, np.nan); cache[coll].append((x, y, F, mm))
                    for _ in range(40):
                        f, t = halves(d["env"], rng); E.append(three_errors(x[f], y[f], x[t], y[t], F[t], mm[t])[:3])
                if E:
                    E = np.array(E); SUM[f"G7.4|{coll}|k{k}_n{n}"] = {"formula": float(np.nanmean(E[:, 0])), "level": float(np.nanmean(E[:, 1])), "vr": float(np.nanmean(E[:, 2])), "share_vr_beats_formula": float(np.mean(E[:, 2] < E[:, 0])), "share_vr_beats_level": float(np.mean(E[:, 2] < E[:, 1])), "n_pairs": len(E)}
                    row += [f"{np.nanmean(E[:, 0]) * 100:.0f}% / {np.nanmean(E[:, 1]) * 100:.0f}% / {np.nanmean(E[:, 2]) * 100:.0f}%", f"{np.mean(E[:, 2] < E[:, 0]):.2f} / {np.mean(E[:, 2] < E[:, 1]):.2f}"]
                else: row += ["n/a", "n/a"]
            for fit, test in (("RL-1", "RL-2"), ("RL-2", "RL-1")):
                E = [three_errors(a[0], a[1], b[0], b[1], b[2], b[3])[:3] for a in cache[fit][:30] for b in cache[test][:30]]
                if E:
                    E = np.array(E); SUM[f"G7.4|{fit}->{test}|k{k}_n{n}"] = {"formula": float(np.nanmean(E[:, 0])), "level": float(np.nanmean(E[:, 1])), "vr": float(np.nanmean(E[:, 2])), "share_vr_beats_formula": float(np.mean(E[:, 2] < E[:, 0])), "share_vr_beats_level": float(np.mean(E[:, 2] < E[:, 1]))}
                    row.append(f"{np.nanmean(E[:, 0]) * 100:.0f}% / {np.nanmean(E[:, 1]) * 100:.0f}% / {np.nanmean(E[:, 2]) * 100:.0f}% ({np.mean(E[:, 2] < E[:, 0]):.2f} / {np.mean(E[:, 2] < E[:, 1]):.2f})")
                else: row.append("n/a")
            rows.append(row)
    c6.md(log, ["Search", "Seeds", "RL-1: formula / level / ratio", "RL-1: ratio beats formula / level", "RL-2: formula / level / ratio", "RL-2: ratio beats formula / level", "fit RL-1, test RL-2 (shares)", "fit RL-2, test RL-1 (shares)"], rows)
    json.dump(c6.jsonable({"settings": {"VR_FLOOR": VR_FLOOR, "N_HALF": N_HALF, "B_X": B_X, "N_STRICT": N_STRICT}, "summary": SUM}), open(OUT + ".json", "w"), indent=1)
    log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
