"""Does a seed index denote the same random seed for every configuration? What the downloaded files
say, and the two-way (configuration x seed index) decomposition for RL-3 and RL-4.

Run:  python -I -B pilots/rev7_gap6_seeds.py
Writes pilots/out/rev7_gap6_seeds.log and pilots/out/rev7_gap6_seeds.json. One process. No network.

Part 1 (documentation; nothing is inferred beyond what the files state)
  RL-1  data/arlbench/: which files exist besides the landscape CSVs; the `seed` column of every CSV (labels per
        configuration).
  RL-2  data/risk_arlbench/: README.md (every line that mentions seeds or runs), the columns of the CSVs, whether any
        seed label exists, the length of each configuration's list of returns.
  RL-3  data/hpo_rl_bench/: the seed label is part of each run's file name (hporl_v3.NAME); labels per landscape from
        the loader's notes in pilots/out/rev7_rl3_cache.log.
  RL-4  the Brax file: the `seed` field of every record, and the return of the untrained policy at 0 steps per seed.
Part 2 (data): two-way analysis of variance without replication and the permutation test of rev6_seeds_crossed.py
  (seed labels permuted within every configuration, 4,000 permutations; imported unchanged) on the final returns of
  RL-3 (main loader variant, floor rule over all ten checkpoints) and RL-4 (ten checkpoints 4, 8, ..., 40, floor from
  those). Holm correction within each collection. The RL-1 and RL-2 results are in pilots/out/rev6_seeds_crossed.log.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import glob, json, os, re, sys
import numpy as np, pandas as pd
sys.dont_write_bytecode = True; sys.path.insert(0, "pilots")
import rev6_common as c6
import rev7_common as c7
import rev6_seeds_crossed as sc

OUT = "pilots/out/rev7_gap6_seeds"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(p) - i) * p[j])); adj[j] = run
    return adj


def main():
    log = c6.Log(OUT + ".log"); res = {}
    # ------------------------------------------------------------------------------------------- Part 1
    log("## Part 1. What the material on disk states\n")
    fs = sorted(glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")); other = [f for f in glob.glob(_paths.DATA + "/arlbench/**", recursive=True) if os.path.isfile(f) and not f.endswith(".csv") and "/.cache/" not in f]
    tree = glob.glob(_paths.DATA + "/arlbench/.cache/huggingface/trees/*.json"); listed = sorted(json.load(open(tree[0]))["files"]) if tree else []
    rows = nanseed = bad = 0; sets = set()
    for f in fs:
        d = pd.read_csv(f, usecols=["config_id", "seed"]); rows += len(d); nanseed += int(d.seed.isna().sum())
        g = d.dropna(subset=["seed"]).groupby("config_id").seed.apply(lambda s: tuple(sorted({int(x) for x in s}))); sets |= set(g.values); bad += int((g.apply(len) != 10).sum())
    res["RL-1"] = {"csv_files": len(fs), "non_csv_files_on_disk": other, "files_listed_by_the_hub_tree_but_not_downloaded": [x for x in listed if not x.startswith("landscapes/")], "rows": rows, "rows_without_seed_label": nanseed,
                   "distinct_seed_label_sets_over_configurations": [list(s) for s in sets], "configurations_without_ten_labels": bad}
    log(f"RL-1 (data/arlbench): {len(fs)} landscape CSVs; other files on disk: {other or 'none'}; the hub's file listing cached at download time names {[x for x in listed if not x.startswith('landscapes/')]}, which were NOT downloaded.")
    log(f"   Every CSV has a `seed` column: {rows:,} rows, {nanseed} without a label; the set of labels of a configuration is {[list(s) for s in sets]} for every configuration of every file ({bad} configurations with another count).")
    log("   The files therefore LABEL ten seeds 0..9 identically for every configuration. No file on disk says what the label is (the value passed to the random-number generator, or a run counter): the dataset's README and the ARLBench code are not on disk.")
    readme = open(_paths.DATA + "/risk_arlbench/README.md").read().splitlines(); hits = [ln.strip() for ln in readme if re.search(r"seed|runs each|mapping", ln, re.I)]
    f2 = sorted(glob.glob(_paths.DATA + "/risk_arlbench/dataset/*.csv")); cols = set(); lens = set(); raw_cols = set()
    for f in f2:
        d = pd.read_csv(f); cols |= set(d.columns); lens |= {len(re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan|-?inf", s)) for s in d.performance}
    for f in sorted(glob.glob(_paths.DATA + "/risk_arlbench/dataset_raw/*.csv")): raw_cols |= set(pd.read_csv(f, nrows=2).columns)
    res["RL-2"] = {"readme_lines_on_seeds": hits, "csv_files": len(f2), "columns_with_seed_in_name": sorted(c for c in cols | raw_cols if "seed" in c.lower()), "non_hyperparameter_columns": sorted(c for c in cols | raw_cols if not c.startswith("hp_config")),
                   "lengths_of_the_performance_lists": sorted(lens), "budget_column_all_empty": bool(all(pd.read_csv(f, usecols=["budget"]).budget.isna().all() for f in f2))}
    log(f"\nRL-2 (data/risk_arlbench): README.md lines that mention seeds, runs or the mapping:"); [log("   | " + h) for h in hits]
    log(f"   {len(f2)} CSVs (and their _raw versions); columns other than hyperparameters: {res['RL-2']['non_hyperparameter_columns']}; columns with 'seed' in the name: {res['RL-2']['columns_with_seed_in_name'] or 'none'}; `budget` empty in every file: {res['RL-2']['budget_column_all_empty']}.")
    log(f"   `performance` is one list per configuration; list lengths found: {sorted(lens)}. The files carry NO seed label. The README states that the data map (training steps, seed, configuration) to performance and that there are 50 runs each; it does not say that position j of a list is the same seed for every configuration. The code repository it points to is not on disk.")
    notes = [ln for ln in open("pilots/out/rev7_rl3_cache.log") if ln.startswith("main") and "seeds=" in ln]; labs = {}
    for ln in notes: labs.setdefault(re.search(r"seeds=(\[[^\]]*\])", ln).group(1), []).append(ln.split()[1] + " " + ln.split()[2])
    res["RL-3"] = {"seed_label_sets": {k: len(v) for k, v in labs.items()}, "file_name_pattern": "…_seed<N>[_eval].json (hporl_v3.NAME)"}
    log(f"\nRL-3 (data/hpo_rl_bench): the seed label is the `_seed<N>` part of each run's file name (pattern hporl_v3.NAME); the loader aligns runs by that label. Label sets over the 38 landscapes: " + "; ".join(f"{k} in {len(v)}" for k, v in labs.items()) + ". No README or code of the benchmark is on disk; the meaning of the label is not documented there.")
    import rl4_brax as bx
    Yb, info, _ = bx.load_brax(); envs = info["envs"]
    res["RL-4"] = {"seed_labels": info["seed_labels"]}
    step0 = {e: [int(len(np.unique(Yb[e][:, s, 0][np.isfinite(Yb[e][:, s, 0])]))) for s in range(Yb[e].shape[1])] for e in envs}; res["RL-4"]["distinct_untrained_returns_per_seed"] = step0; res["RL-4"]["configs"] = {e: int(Yb[e].shape[0]) for e in envs}
    log(f"\nRL-4 (Brax SAC sweep): every record has a `seed` hyperparameter; labels {info['seed_labels']}. The return of the UNTRAINED policy (evaluation 0, at 0 environment steps) takes this many distinct values over the configurations of one seed label: " +
        "; ".join(f"{e}: {step0[e]} of {Yb[e].shape[0]} configurations" for e in envs) + ". Where that count is far below the number of configurations, configurations that share the network architecture start from the same initial policy and the same evaluation episodes under one seed label: for RL-4 the label is a random seed common to configurations, shown by the data themselves.")
    # ------------------------------------------------------------------------------------------- Part 2
    log("\n## Part 2. Two-way decomposition (configuration x seed index) with the permutation test, RL-3 and RL-4\n")
    for coll, L in (("RL-3 (main variant)", c7.load("RL-3:main")), ("RL-4", [(e, e, c7.floor_rule(Yb[e][:, :, bx.IDX])[:, :, -1]) for e in envs])):
        rows = []; out = []
        for li, (name, env, Y) in enumerate(L):
            if np.ptp(Y) == 0: continue
            a = sc.perm_test(Y, np.random.default_rng([760, li, len(coll)])); a["name"] = name; a["C"], a["S"] = Y.shape; out.append(a)
        ph = holm([a["p_perm"] for a in out])
        for a, h in zip(out, ph):
            a["p_holm"] = float(h); rows.append([a["name"], a["C"], a["S"], f"{a['F_seed']:.2f}", f"{a['p_perm']:.4f}", f"{h:.3f}", f"{a['seed_share_of_within'] * 100:.1f}%", f"{a['null_share_p95'] * 100:.1f}%"])
        c6.md(log, ["Landscape", "C", "S", "F (seed index)", "p (permutation)", "Holm p", "seed-index share of within-configuration variance", "95th percentile of that share under permutation"], rows)
        sh = np.array([a["seed_share_of_within"] for a in out]); p = np.array([a["p_perm"] for a in out])
        res[coll] = {"per_landscape": out, "n": len(out), "n_p05": int((p < 0.05).sum()), "n_holm05": int((ph < 0.05).sum()), "share_median": float(np.median(sh)), "share_max": float(sh.max()), "n_share_above_2pct": int((sh > 0.02).sum())}
        log(f"\n{coll}: seed-index effect at p < 0.05 in {int((p < 0.05).sum())} of {len(out)} landscapes ({int((ph < 0.05).sum())} after Holm); share of within-configuration variance: median {np.median(sh) * 100:.1f}%, above 2% in {int((sh > 0.02).sum())}, largest {sh.max() * 100:.1f}% ({out[int(sh.argmax())]['name']}).\n")
    json.dump(c6.jsonable(res), open(OUT + ".json", "w"), indent=1); log(f"done in {c6.time.time() - c6.T0:.0f}s")


if __name__ == "__main__":
    main()
