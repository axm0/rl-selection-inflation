"""HPO-RL-Bench with the two loader fixes from an internal check.
hporl_v3.py is left unchanged so its numbers remain reproducible as the "drop" sensitivity.

Differences from hporl_v3.load_env:
- A run that stops before N evaluations (including runs with fewer than 20) is KEPT and treated as failed from the
  point it stopped: its missing checkpoints are NaN, which analyse() sets to the floor (first quartile minus three
  interquartile ranges), the rule used for failed runs in the other collections. hporl_v3 dropped such runs and
  with them the whole configuration, which removed, for example, 95% of SAC Hopper's learning-rate 0.1 level.
  Configurations for which a seed's file does not exist at all are dropped in the main variant. An internal check
  showed that missing files go with failure (SAC Pendulum: 85% of the
  existing runs of the dropped configurations stopped early), so the "missing_failed" variant keeps every
  configuration that has at least one of the shared seeds and counts each missing seed as a failed run.
- Configurations whose curves are identical on every seed and checkpoint AND whose recorded hyperparameters are
  identical are counted once (DQN on Atari: the epsilon level in the file name has no effect, so every configuration
  appeared three times). A configuration with any failed (NaN) checkpoint is never merged (SAC
  files do not record tau, so failed configurations that differ only in tau would compare equal).
  A landscape that falls below 100 distinct configurations after this LEAVES THE COLLECTION (DQN Enduro-v0: 36
  distinct configurations; every DQN Atari landscape with that layout goes the same way).
- The common length N is chosen from runs with at least 20 evaluations, as in hporl_v3, so a
  block of very short runs cannot become N.
Variants written by the main program:
  main            missing seed files drop the configuration; failed runs at the floor Q1 - 3 IQR (as elsewhere)
  floor_min       as main, failed runs at the lowest finite return instead (the Q1 - 3 IQR floor sits far outside
                  the data on some landscapes: -443.7 on SAC Hopper where the lowest real return is -2.1)
  missing_failed  missing seed files count as failed runs
Usage: python pilots/hporl_v4.py [ALG ...]      writes pilots/out/hporl_v4.json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_hporl()
import collections, glob, json, os, re, sys, zlib
import numpy as np
sys.path.insert(0, "pilots")
import hporl_v3 as h3

ROOT, NAME, STATIC = h3.ROOT, h3.NAME, h3.STATIC


def load_env(alg, env, missing="drop"):
    dirs = [d for d in sorted(glob.glob(f"{ROOT}/{alg}/{env}_[0-9]")) if os.path.exists(d + "/.complete")]
    if not dirs:
        return None, "incomplete download"
    runs = collections.defaultdict(dict); hp = {}
    for d in dirs:
        for root, _, files in os.walk(d):
            for n in files:
                m = NAME.match(n)
                if not m or not STATIC.match(m["body"]): continue
                key = (re.sub(r"_-?\d+(?:\.\d+)?", "", m["body"]), m["body"]); s = int(m["seed"])
                if s in runs[key]: continue
                try:
                    j = json.load(open(os.path.join(root, n))); r = j["returns_eval"]
                except Exception:
                    continue
                runs[key][s] = np.asarray(r, float)
                hp.setdefault(key, tuple(sorted((k_, v_) for k_, v_ in j.items() if not isinstance(v_, (list, dict)))))
    lens = np.array([len(v) for d_ in runs.values() for v in d_.values()])
    if lens.size == 0:
        return None, "no static runs found"
    full = lens[lens >= 20]  # N from runs of at least 20 evaluations, as in hporl_v3; shorter runs are failures, not a length
    if full.size == 0:
        return None, "no run with at least 20 evaluations"
    vals, cnts = np.unique(full, return_counts=True)
    if not (cnts >= 0.25 * full.size).any():
        return None, f"ragged run lengths: no length shared by a quarter of the runs (median {int(np.median(full))} of max {int(full.max())} evaluations)"
    N = int(vals[cnts >= 0.25 * full.size].min()); idx = (np.arange(1, 11) * N) // 10 - 1
    assert idx.min() >= 0, (alg, env, N)
    n_short = int((lens < N).sum()); n_long = int((lens > N).sum())

    def at_checkpoints(v):
        out = np.full(10, np.nan); ok = idx < len(v); out[ok] = v[idx[ok]]; return out
    for key in list(runs):
        runs[key] = {s_: at_checkpoints(v) for s_, v in runs[key].items()}
    best = (None, None, None)
    for layout in sorted({k[0] for k in runs}):
        cfgs = [k for k in runs if k[0] == layout]; cnt = collections.Counter(s for k in cfgs for s in runs[k])
        for share in (0.95, 0.70):
            seeds = sorted(s for s, c in cnt.items() if c >= share * len(cfgs))
            if missing == "drop":
                keep = sorted(k for k in cfgs if all(s in runs[k] for s in seeds))
            else:  # a missing seed file of a configuration that was run at all counts as a failed run
                keep = sorted(k for k in cfgs if any(s in runs[k] for s in seeds))
            if len(seeds) >= 4 and len(keep) >= 100 and (best[0] is None or len(keep) * len(seeds) > best[0].shape[0] * best[0].shape[1]):
                nanrun = np.full(10, np.nan)
                best = (np.array([[runs[k].get(s, nanrun) for s in seeds] for k in keep]), layout, seeds, len(cfgs), keep,
                        int(sum(s not in runs[k] for k in keep for s in seeds)))
    if best[0] is None:
        return None, "no layout with at least 4 shared seeds and 100 configurations"
    Y, keep = best[0], best[4]
    # Duplicates: configurations whose hyperparameters RECORDED INSIDE the files are identical (the file name carries
    # a level the run did not use, e.g. epsilon for DQN on Atari) and whose curves are identical too. Configurations
    # that merely have equal curves (all runs failed, or all flat at a floor return) are NOT merged.
    # A configuration with any NaN is never merged; each configuration is compared with every kept member of its group.
    seen, first = collections.defaultdict(list), []
    for i, k in enumerate(keep):
        if np.isfinite(Y[i]).all() and any(np.array_equal(Y[i], Y[j]) for j in seen[hp[k]]): continue
        seen[hp[k]].append(i); first.append(i)
    n_dup = len(Y) - len(first); Y = Y[first]
    if len(Y) < 100:
        return None, f"only {len(Y)} distinct configurations after removing {n_dup} exact duplicates"
    n_failed = int(np.isnan(Y[:, :, -1]).sum())
    return Y, (f"dirs={[os.path.basename(d) for d in dirs]} layout={best[1]} seeds={best[2]} evals_used={N} grid={best[3]} kept={len(Y)} "
               f"duplicates_removed={n_dup} runs_failed_before_end={n_failed} of {Y.shape[0] * Y.shape[1]} missing_seed_files_counted_failed={best[5]} short_runs_in_files={n_short} longer_runs_truncated={n_long}")


VARIANTS = (("main", "drop", "iqr"), ("floor_min", "drop", "min"), ("missing_failed", "fail", "iqr"))

if __name__ == "__main__":
    algs = sys.argv[1:] or ["PPO", "DQN", "SAC"]; res = {v[0]: {} for v in VARIANTS}; res["skipped"] = {}
    for alg in algs:
        for env in sorted({os.path.basename(d)[:-2] for d in glob.glob(f"{ROOT}/{alg}/*_[0-9]")}):
            for name, missing, floor in VARIANTS:
                Y, note = load_env(alg, env, missing=missing)
                if Y is None:
                    if name == "main":
                        res["skipped"][f"{alg}|{env}"] = note; print(f"{alg:4s} {env:18s} skipped: {note}", flush=True)
                    continue
                frac_failed = float(np.isnan(Y[:, :, -1]).mean())
                if name != "main" and frac_failed == 0.0 and missing == "drop":
                    continue  # no failed run: floor_min is identical to main
                if name == "missing_failed" and "missing_seed_files_counted_failed=0 " in note:
                    continue  # nothing missing: identical to main
                if floor == "min":
                    Y = np.where(np.isfinite(Y), Y, np.nanmin(Y))
                rng = np.random.default_rng([2028, zlib.crc32(f"{alg}|{env}".encode())])
                r = h3.analyse(Y, rng); r["note"] = note; r["frac_failed"] = frac_failed; res[name][f"{alg}|{env}"] = r
                print(f"{name:14s} {alg:4s} {env:18s} C={r['n_cfg']:4d} S={r['n_seeds']:2d} failed {100*frac_failed:.1f}% ICC {r['icc_all']:.2f}/{r['icc_topq']:.2f}~{r['icc_topq_crossfit']:.2f} rank@100% {r['rank_t10']:.2f} "
                      f"infl k64 n1/n3 {r['infl_k64_n1']:.2f}/{r['infl_k64_n3']:.2f} | SH-RS1 " + " ".join(f"B{b}:{r[f'SHmRS1_B{b}']:+.3f}" for b in r["budgets"]) + f" | {note}", flush=True)
                json.dump(res, open("pilots/out/hporl_v4.json", "w"), indent=1)
