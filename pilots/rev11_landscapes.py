"""What each landscape looks like, and the headline medians
without the landscapes whose final returns mostly sit at their minimum.

Run:  python -I pilots/rev11_landscapes.py      (data in $DATA_DIR or ./data)
Writes pilots/out/rev11_landscapes.json and pilots/out/rev11_landscapes.log. CPU only, one process, under a minute.


Part A, from the raw files, per landscape of RL-1 (42) and RL-2 (19):
  the array analysed is the one the paper's loaders return (rev5_reliability.load_rl1 / load_rl2, i.e. arl_v2.load
  and arl_rep50.load): final returns after the floor rule (missing or non-finite values, and values below
  Q1 - 3 IQR, are set to Q1 - 3 IQR; RL-1's floor is computed over all ten checkpoints, RL-2 has final returns only).
  This script reads the raw file a second time only to recover the floor value and the raw final returns, and checks
  that applying the rule to them gives the loader's array exactly.
    at_min_final      share of final returns equal to the landscape's smallest final return (after the floor rule)
    missing_final     share of final returns that are missing or non-finite in the raw file
    clipped_final     share of final returns that are finite and below the floor in the raw file
    set_to_floor_final  missing_final + clipped_final: the share of final returns the floor rule changed. This is
                      the quantity of Appendix A ("values at the floor, counting missing runs")
    set_to_floor_all  RL-1 only: the same share over all ten checkpoints (an earlier draft printed 10% to 36%)
    at_floor_final    share of final returns equal to the floor after the rule. It exceeds set_to_floor_final where
                      the floor coincides with a return the task itself produces (a lower bound of the return with
                      an interquartile range of zero), so it is not used for the Appendix A sentence
    reliability       single-run reliability: one-way intraclass correlation over all seeds (rev6_common.anova1)
    pooled_sd         pooled seed SD: root of the mean within-configuration variance (ddof 1), in return units
    flagged_cells     in how many of the six cells (best of 4, 8, 16 on 3 and 5 seeds) the winner's own standard
                      error is exactly zero in more than 5% of searches (rev6_units.json, the rule of Table 3)
  reliability and pooled_sd are checked against the values saved in rev7_inflation_rl12.json.

Part B, the six cells with and without the "mostly at the minimum" landscapes (at_min_final > 0.5):
  median over landscapes of the inflation in pooled seed SDs (per-landscape "meas" of rev7_inflation_rl12.json, the
  run behind Table 2) and in the winner's own standard error (per-landscape "ii_ratio_of_means" of rev6_units.json,
  the run behind Table 3). No search is replayed here: a median over a subset of landscapes needs only the saved
  per-landscape values.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, os, sys
import numpy as np, pandas as pd
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6
import rev5_reliability as r5

OUT = "pilots/out/rev11_landscapes"
CELLS = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]
FLAG = 0.05; HALF = 0.5


def floor_of(v):
    v = v[np.isfinite(v)]; q1, q3 = np.percentile(v, [25, 75]); return float(q1 - 3 * (q3 - q1))


def raw_rl1(f):
    """Raw (configurations, seeds, checkpoints) array of one RL-1 file, built as arl_v2.load builds it, before the floor."""
    d = pd.read_csv(f, usecols=["config_id", "training_steps", "performance", "seed"])
    ts, cs, ss = (np.sort(d[c].unique()) for c in ("training_steps", "config_id", "seed"))
    Y = np.full((len(cs), len(ss), len(ts)), np.nan)
    Y[np.searchsorted(cs, d.config_id), np.searchsorted(ss, d.seed), np.searchsorted(ts, d.training_steps)] = d.performance
    return Y


def raw_rl2(f):
    d = pd.read_csv(f); return np.array([np.array(r5.re.compile(r5.NUM_PATTERN).findall(s), dtype=float) for s in d.performance])


def describe(F, raw_final, floor):
    """F: final returns after the floor rule (C x S); raw_final: before it."""
    a = c6.anova1(F); miss = ~np.isfinite(raw_final); clip = np.isfinite(raw_final) & (raw_final < floor)
    return {"C": int(F.shape[0]), "S": int(F.shape[1]), "floor": floor, "min_final": float(F.min()), "min_is_floor": bool(F.min() == floor),
            "at_min_final": float((F == F.min()).mean()), "at_floor_final": float((F == floor).mean()),
            "missing_final": float(miss.mean()), "clipped_final": float(clip.mean()), "set_to_floor_final": float((miss | clip).mean()),
            "configs_all_seeds_equal": float((np.ptp(F, axis=1) == 0).mean()),
            "reliability": float(a["icc"]), "pooled_sd": float(np.sqrt(a["msw"]))}


def main():
    log = c6.Log(OUT + ".log")
    infl = json.load(open("pilots/out/rev7_inflation_rl12.json"))["per_landscape"]
    units = json.load(open("pilots/out/rev6_units.json"))["per_landscape"]
    # For RL-2 the inflation in both units and the share of searches with a zero error bar are those of the
    # longer run rev13_precise.py (300,000 selection subsets per landscape), which Tables 3 and 4 print. Where that run
    # topped up the median landscape of a search size, the pooled value is used.
    if os.path.exists("pilots/out/rev13_precise.json"):
        p13 = json.load(open("pilots/out/rev13_precise.json")); top = {(v["topup_of_median_landscape"]["landscape"], key): v["topup_of_median_landscape"]["own_se_pooled"] for key, v in p13["summary"].items() if "topup_of_median_landscape" in v}
        i2 = {r["name"]: r for r in infl["RL-2"]}; u2 = {r["name"]: r for r in units["RL-2"]}
        for r in p13["per_landscape"]:
            for k, n in CELLS:
                key = f"k{k}_n{n}"; c = r["cells"][key]; i2[r["name"]]["cells"][key]["meas"] = c["measured"]
                u2[r["name"]]["cells"][key]["ii_zero_share"] = c["zero_share"]; u2[r["name"]]["cells"][key]["ii_ratio_of_means"] = top.get((r["name"], key), c["own_se"])
        RL2_SOURCE = "rev13_precise.json"
    else: RL2_SOURCE = "rev7_inflation_rl12.json and rev6_units.json"
    RES = {"settings": {"flag_share": FLAG, "half": HALF, "cells": [f"k{k}_n{n}" for k, n in CELLS], "rl2_inflation_from": RL2_SOURCE}, "per_landscape": {}, "summary": {}}

    # ---------------------------------------------------------------------------------------- Part A
    for coll in ("RL-1", "RL-2"):
        loaded = {n: (e, Y) for n, e, Y in c6.load(coll)}; rows = []
        if coll == "RL-1":
            files = {os.path.basename(f)[:-4]: f for f in sorted(r5._glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv"))}
        else:
            files = {os.path.basename(f)[:-4]: f for f in r5.rl2_files()}
        assert set(loaded) <= set(files), (coll, sorted(set(loaded) - set(files)))
        sav = {l["name"]: l for l in infl[coll]}; un = {l["name"]: l for l in units[coll]}
        assert set(sav) == set(loaded) == set(un), coll
        for name in sorted(loaded):
            env, F = loaded[name]
            if coll == "RL-1":
                raw = raw_rl1(files[name]); floor = floor_of(raw); raw_final = raw[:, :, -1]
                Yall = np.maximum(np.where(np.isfinite(raw), raw, floor), floor)
                assert np.array_equal(Yall[:, :, -1], F), name                      # the loader's array, reproduced exactly
                at_floor_all = float((Yall == floor).mean()); miss_all = float((~np.isfinite(raw)).mean())
                set_all = float((~np.isfinite(raw) | (raw < floor)).mean())
            else:
                raw_final = raw_rl2(files[name]); floor = floor_of(raw_final)
                assert np.array_equal(np.maximum(np.where(np.isfinite(raw_final), raw_final, floor), floor), F), name
                at_floor_all = None; miss_all = None; set_all = None
            r = describe(F, raw_final, floor); r.update({"name": name, "env": env, "at_floor_all_checkpoints": at_floor_all, "missing_all_checkpoints": miss_all, "set_to_floor_all_checkpoints": set_all})
            assert abs(r["reliability"] - sav[name]["icc"]) < 1e-9 and abs(r["pooled_sd"] - sav[name]["sd"]) <= 1e-9 * max(1.0, sav[name]["sd"]), name
            zs = [un[name]["cells"][f"k{k}_n{n}"]["ii_zero_share"] for k, n in CELLS]
            r["zero_se_share"] = {f"k{k}_n{n}": float(z) for (k, n), z in zip(CELLS, zs)}; r["flagged_cells"] = int(sum(z > FLAG for z in zs))
            r["mostly_at_min"] = bool(r["at_min_final"] > HALF)
            for k, n in CELLS:
                key = f"k{k}_n{n}"; r[f"infl_pooled_sd_{key}"] = float(sav[name]["cells"][key]["meas"]); r[f"infl_own_se_{key}"] = float(un[name]["cells"][key]["ii_ratio_of_means"])
            rows.append(r)
        RES["per_landscape"][coll] = rows
        log(f"\n## A. {coll}: {len(rows)} landscapes (final checkpoint; shares in % of final returns)\n")
        hdr = ["landscape", "at minimum %", "equal to the floor %", "missing %", "clipped %", "set to the floor %"] + (["set to the floor, all 10 checkpoints %"] if coll == "RL-1" else []) + ["reliability", "pooled seed SD", "flagged cells of 6", "mostly at minimum"]
        tab = []
        for r in rows:
            tab.append([r["name"], "%.1f" % (100 * r["at_min_final"]), "%.1f" % (100 * r["at_floor_final"]), "%.1f" % (100 * r["missing_final"]), "%.1f" % (100 * r["clipped_final"]), "%.1f" % (100 * r["set_to_floor_final"])]
                       + (["%.1f" % (100 * r["set_to_floor_all_checkpoints"])] if coll == "RL-1" else []) + ["%.3f" % r["reliability"], "%.4g" % r["pooled_sd"], str(r["flagged_cells"]), "yes" if r["mostly_at_min"] else ""])
        c6.md(log, hdr, tab)
        heavy_final = [r for r in rows if r["set_to_floor_final"] > 0.10]; heavy_all = [r for r in rows if (r["set_to_floor_all_checkpoints"] or 0) > 0.10]
        most = [r for r in rows if r["mostly_at_min"]]; fl = [r for r in rows if r["flagged_cells"] > 0]
        S = {"n": len(rows), "median_reliability": float(np.median([r["reliability"] for r in rows])),
             "set_to_floor_final_gt10": {"names": [r["name"] for r in heavy_final], "shares": [r["set_to_floor_final"] for r in heavy_final]},
             "set_to_floor_all_gt10": {"names": [r["name"] for r in heavy_all], "shares_all": [r["set_to_floor_all_checkpoints"] for r in heavy_all], "shares_final_same_landscapes": [r["set_to_floor_final"] for r in heavy_all]},
             "max_set_to_floor_final": max(r["set_to_floor_final"] for r in rows), "n_set_to_floor_final": sum(r["set_to_floor_final"] > 0 for r in rows), "max_missing_final": max(r["missing_final"] for r in rows), "max_clipped_final": max(r["clipped_final"] for r in rows),
             "n_any_at_floor_final": sum(r["at_floor_final"] > 0 for r in rows),
             "mostly_at_min": {"names": [r["name"] for r in most], "shares": [r["at_min_final"] for r in most]},
             "flagged_any_cell": [r["name"] for r in fl], "flagged_by_cell": {f"k{k}_n{n}": sum(r["zero_se_share"][f"k{k}_n{n}"] > FLAG for r in rows) for k, n in CELLS},
             "mostly_at_min_and_flagged": [r["name"] for r in most if r["flagged_cells"] > 0]}
        RES["summary"][coll] = S
        log(f"\n{coll}: median reliability {S['median_reliability']:.3f}.")
        log(f"{coll}: landscapes with more than 10% of FINAL returns set to the floor (missing or clipped): {len(heavy_final)}: " + ", ".join(f"{r['name']} {100 * r['set_to_floor_final']:.1f}%" for r in heavy_final))
        if coll == "RL-1":
            log(f"{coll}: landscapes with more than 10% of the values of ALL TEN checkpoints set to the floor: {len(heavy_all)}: "
                + ", ".join(f"{r['name']} {100 * r['set_to_floor_all_checkpoints']:.1f}% (final checkpoint {100 * r['set_to_floor_final']:.1f}%)" for r in heavy_all))
        log(f"{coll}: landscapes with any final return equal to the floor: {S['n_any_at_floor_final']}; with any set to it: {S['n_set_to_floor_final']}; largest share missing {100 * S['max_missing_final']:.1f}%, clipped {100 * S['max_clipped_final']:.1f}%.")
        log(f"{coll}: landscapes with more than half of final returns at the minimum: {len(most)}: " + ", ".join(f"{r['name']} {100 * r['at_min_final']:.1f}%" for r in most))
        log(f"{coll}: flagged in at least one of the six cells: {len(fl)}; by cell {S['flagged_by_cell']}; mostly at the minimum and flagged: {len(S['mostly_at_min_and_flagged'])}.")

    # ---------------------------------------------------------------------------------------- Part B
    log("\n## B. Medians over landscapes of the inflation, all landscapes / without those mostly at the minimum / those alone\n")
    for coll in ("RL-1", "RL-2"):
        rows = RES["per_landscape"][coll]; keep = [r for r in rows if not r["mostly_at_min"]]; drop = [r for r in rows if r["mostly_at_min"]]; B = {}; tab = []
        for k, n in CELLS:
            key = f"k{k}_n{n}"; o = {"n_all": len(rows), "n_kept": len(keep), "n_dropped": len(drop)}
            for unit in ("pooled_sd", "own_se"):
                f = lambda L: float(np.median([r[f"infl_{unit}_{key}"] for r in L])) if L else None
                o[unit] = {"all": f(rows), "without": f(keep), "dropped_alone": f(drop)}
            B[key] = o
            fm = lambda x, d: "n/a" if x is None else f"%.{d}f" % x
            tab.append([f"best of {k}", n] + [fm(o["pooled_sd"][a], 3) for a in ("all", "without", "dropped_alone")] + [fm(o["own_se"][a], 2) for a in ("all", "without", "dropped_alone")])
        RES["summary"][coll]["medians"] = B
        log(f"{coll}: {len(rows)} landscapes, {len(drop)} mostly at the minimum, {len(keep)} kept")
        c6.md(log, ["Search", "Seeds", "pooled SDs: all", "without", "those alone", "own SEs: all", "without", "those alone"], tab); log("")
    json.dump(c6.jsonable(RES), open(OUT + ".json", "w"), indent=1)
    log(f"wrote {OUT}.json")


if __name__ == "__main__":
    main()
