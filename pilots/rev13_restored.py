"""Section 8 and Appendix A: the three Risk-Aware ARLBench (RL-2) landscapes whose released files omit
configurations, measured again with those configurations restored.

Run:  python -I -B pilots/rev13_restored.py      -> pilots/out/rev13_restored.{json,log}     needs dataset/ and dataset_raw/

The released files of ppo_cc_pendulum, ppo_cc_continuous_mountain_car and ppo_brax_halfcheetah hold 494, 464 and 318
of 512 configurations: the dataset's preprocessing removed configurations with a NaN return (18, 48, 182) and, in the
third, 12 more whose absolute mean return exceeds 1e5. The raw files (dataset_raw/) hold all 512. Here every raw
configuration is kept and passed through the paper's floor rule: non-finite returns are set to Q1 - 3 IQR of the
landscape's finite raw values, and lower values are clipped to it.
Measured, for the released and the restored version of each of the three landscapes, at the six search sizes: the
inflation of the winner's search-time score in pooled seed SDs and in the winner's own standard error (identity
design of rev7_inflation.py: selection subset of n seeds, held-out mean on all other seeds, R random subsets; best of
k integrated out; ties at random), the formula of Section 3.2 (inputs from 300 random halves of the seeds) and the
reliability of one run. Then the dataset medians of Table 3 and Table 4 with the three landscapes replaced by their
restored versions; the other 16 landscapes are computed here with the same code, so that both medians come from one run.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data(); _paths.need_data("MANIFEST.rl2raw.sha256")
import csv, json, math, sys
import numpy as np
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6

OUT = "pilots/out/rev13_restored"; R = 30000; CHUNK = 2000; N_HALF = 300
SIX = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]; THREE = ("ppo_cc_pendulum", "ppo_cc_continuous_mountain_car", "ppo_brax_halfcheetah")


def read_raw(name):
    rows = []
    with open(_os.path.join(_paths.DATA, "risk_arlbench", "dataset_raw", name + "_raw.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append([float(x) if x.strip().lower() not in ("nan", "") else float("nan") for x in r["performance"].strip().strip("[]").replace("\n", " ").split(",")])
    return np.array(rows, float)


def floor_rule(raw):
    v = raw[np.isfinite(raw)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
    return np.maximum(np.where(np.isfinite(raw), raw, fl), fl), float(fl)


def measure(Y, rng):
    C, S = Y.shape; tol = c6.TIE_REL * np.ptp(Y); tot = Y.sum(1); sd = math.sqrt(Y.var(1, ddof=1).mean()); W = {k: c6.rank_weights(C, k) for k in (4, 8, 16)}; out = {}
    for n in (3, 5):
        acc = {k: [[], [], []] for k in W}
        for c0 in range(0, R, CHUNK):
            sel = np.argsort(rng.random((CHUNK, S)), 1)[:, :n]; Ys = Y[:, sel]; sx = Ys.sum(2); X = (sx / n).T; T = ((tot[:, None] - sx) / (S - n)).T; se = (Ys.std(2, ddof=1) / math.sqrt(n)).T
            o = c6.tie_order(X, rng, tol); d = np.take_along_axis(X - T, o, 1); s = np.take_along_axis(se, o, 1)
            for k in W: acc[k][0].append(d @ W[k]); acc[k][1].append(s @ W[k]); acc[k][2].append((s <= tol).astype(float) @ W[k])
        for k in W:
            d, s, z = (float(np.concatenate(v).mean()) for v in acc[k])
            out[f"k{k}_n{n}"] = {"pooled_sd_units": d / sd, "own_se": d / s if s > 0 else float("inf"), "zero_share": z}
    F = {key: [] for key in out}
    for _ in range(N_HALF):
        Z = Y[:, rng.permutation(S)[: S // 2]]; an = c6.anova1(Z)
        for k, n in SIX:
            den = math.sqrt(an["sb2"] + an["sw2"] / n); F[f"k{k}_n{n}"].append(c6.emax(k) * (an["sw2"] / n) / den if den > 0 else float("nan"))
    for key in out: out[key]["formula"] = float(np.nanmean(F[key]) / sd)
    return {"C": C, "pooled_sd": sd, "reliability": c6.anova1(Y)["icc"], "cells": out}


def main():
    log = c6.Log(OUT + ".log"); log(f"rev13_restored.py  numpy {np.__version__}; {R} random selection subsets per landscape and n")
    L = c6.load("RL-2"); res = {"settings": {"R": R, "halvings": N_HALF}, "released": {}, "restored": {}, "raw": {}}
    for li, (name, env, Y) in enumerate(L):
        res["released"][name] = measure(Y, np.random.default_rng([1330, li, 0])); res["released"][name]["env"] = env
        if name in THREE:
            raw = read_raw(name); Yr, fl = floor_rule(raw); nan_cfg = ~np.isfinite(raw).all(1); big = (np.abs(np.nanmean(np.where(np.isfinite(raw), raw, np.nan), 1)) > 1e5) & ~nan_cfg if (~nan_cfg).any() else nan_cfg
            res["raw"][name] = {"configurations": int(raw.shape[0]), "with_non_finite_return": int(nan_cfg.sum()), "finite_with_abs_mean_above_1e5": int(big.sum()), "released": int(Y.shape[0]),
                                "omitted": int(raw.shape[0] - Y.shape[0]), "floor_restored": fl, "share_of_returns_set_to_floor": float(((~np.isfinite(raw)) | (raw < fl)).mean())}
            res["restored"][name] = measure(Yr, np.random.default_rng([1330, li, 1])); res["restored"][name]["env"] = env
            log(f"\n{name}: raw {raw.shape[0]} configurations, {int(nan_cfg.sum())} with a non-finite return, {int(big.sum())} finite with |mean| > 1e5; released {Y.shape[0]}; restored floor {fl:.4g}; returns set to the floor {res['raw'][name]['share_of_returns_set_to_floor'] * 100:.1f}%")
            for v in ("released", "restored"):
                m = res[v][name]; log(f"   {v:9s} reliability {m['reliability']:.3f}, pooled seed SD {m['pooled_sd']:.4g}; inflation, pooled seed SDs / own standard errors / formula, six search sizes: " + "; ".join(f"{m['cells'][f'k{k}_n{n}']['pooled_sd_units']:.3f} / {m['cells'][f'k{k}_n{n}']['own_se']:.3f} / {m['cells'][f'k{k}_n{n}']['formula']:.3f}" for k, n in SIX))
    SUM = {}; log("\nDataset medians over the 19 landscapes: as released -> with the three landscapes restored (pooled seed SDs; formula; formula / measured; own standard errors)\n"); rows = []
    for k, n in SIX:
        key = f"k{k}_n{n}"; g = lambda D, a: np.array([(res["restored"][nm] if D == "restored" and nm in THREE else res["released"][nm])["cells"][key][a] for nm, _, _ in L])
        S_ = {}
        for D in ("released", "restored"):
            S_[D] = {"measured": float(np.median(g(D, "pooled_sd_units"))), "formula": float(np.median(g(D, "formula"))), "own_se": float(np.median(g(D, "own_se")))}; S_[D]["ratio"] = S_[D]["formula"] / S_[D]["measured"]
        SUM[key] = S_; a, b = S_["released"], S_["restored"]
        rows.append([f"best of {k}", n, f"{a['measured']:.3f} -> {b['measured']:.3f}", f"{a['formula']:.3f} -> {b['formula']:.3f}", f"{a['ratio']:.2f} -> {b['ratio']:.2f}", f"{a['own_se']:.2f} -> {b['own_se']:.2f}"])
    c6.md(log, ["Search", "Seeds", "measured", "formula", "formula / measured", "own standard errors"], rows); res["summary"] = SUM
    json.dump(c6.jsonable(res), open(OUT + ".json", "w"), indent=1); log(f"\ndone in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
