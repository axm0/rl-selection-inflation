"""Summary of the RL-3 rerun (pilots/out/hporl_v4.json) for the appendix on HPO-RL-Bench (Appendix C of the paper).

Reads the saved output of pilots/hporl_v4.py and prints medians, means and counts over landscapes for the three
loader variants. It runs no analysis of the data: every per-landscape value is the one hporl_v4.py saved.

Variants (hporl_v4.py):
  main            missing seed files drop the configuration; failed runs at the floor Q1 - 3 IQR
  floor_min       as main, failed runs at the lowest finite return
  missing_failed  missing seed files count as failed runs
hporl_v4.py writes a variant's entry for a landscape only when it can differ from main (floor_min: the landscape has
a failed run; missing_failed: a seed file is missing). For a collection-level summary each variant is therefore
completed with main's values on the other landscapes ("filled"); summaries on the affected landscapes alone are
printed as well. Landscapes that only missing_failed admits (skipped by main) are listed and not included.

Usage: python -I pilots/paper3_rl3_summary.py     writes pilots/out/paper3_rl3_summary.log and .json
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import collections, json, re, statistics, sys

SRC = "pilots/out/hporl_v4.json"
OUT = "pilots/out/paper3_rl3_summary"
VARIANTS = ("main", "floor_min", "missing_failed")
LEVELS = ("icc_all", "icc_topq", "icc_topq_crossfit", "rank_t1", "rank_t10", "obs_early_final")
INFL = tuple(f"infl_k{k}_n{n}" for k in (8, 16, 64) for n in (1, 3, 5))
BUDGETS = (15, 30, 60)
DIFFS = ("SHmRS1", "n2m1", "n3m1", "n5m1")

d = json.load(open(SRC))
lines = []


def say(s=""):
    lines.append(s)
    print(s)


def med(v):
    return statistics.median(v) if v else float("nan")


def note_int(note, key):
    m = re.search(key + r"=(\d+)", note)
    return int(m.group(1)) if m else 0


main = d["main"]
names = sorted(main)
res = {"source": SRC, "n_main": len(names), "by_algorithm": dict(collections.Counter(k.split("|")[0] for k in names)),
       "skipped": d["skipped"], "variants": {}}

say(f"RL-3 rerun summary from {SRC}")
say(f"main variant: {len(names)} landscapes; by algorithm {res['by_algorithm']}")
say(f"seeds per configuration: {dict(collections.Counter(main[k]['n_seeds'] for k in names))}; "
    f"selection seeds: {dict(collections.Counter(main[k]['n_sel'] for k in names))}")
say(f"budgets available: {dict(collections.Counter(str(main[k]['budgets']) for k in names))}")
say(f"configurations per landscape: min {min(main[k]['n_cfg'] for k in names)}, max {max(main[k]['n_cfg'] for k in names)}")
say()
say(f"skipped by main ({len(d['skipped'])}):")
for k, why in sorted(d["skipped"].items()):
    say(f"  {k}: {why}")
extra = sorted(set(d["missing_failed"]) - set(main))
say(f"admitted by missing_failed only (not in any summary below): {extra}")
res["missing_failed_only"] = extra
say()

for v in VARIANTS:
    own = d[v]
    affected = sorted(k for k in own if k in main) if v != "main" else []
    filled = {k: (own[k] if k in own else main[k]) for k in names}
    cfgs = sum(filled[k]["n_cfg"] for k in names)
    runs = sum(filled[k]["n_cfg"] * filled[k]["n_seeds"] for k in names)
    failed = sum(note_int(filled[k]["note"], "runs_failed_before_end") for k in names)
    missing = sum(note_int(filled[k]["note"], "missing_seed_files_counted_failed") for k in names)
    dups = sum(note_int(filled[k]["note"], "duplicates_removed") for k in names)
    r = {"n_landscapes": len(names), "n_affected": len(affected), "configurations": cfgs, "runs": runs,
         "runs_failed_before_end": failed, "missing_seed_files_counted_failed": missing, "duplicates_removed": dups,
         "landscapes_with_any_failed_run": sum(filled[k]["frac_failed"] > 0 for k in names),
         "landscapes_over_10pct_failed": sum(filled[k]["frac_failed"] > 0.10 for k in names),
         "landscapes_over_50pct_failed": sum(filled[k]["frac_failed"] > 0.50 for k in names), "stats": {}}
    say(f"=== variant {v}: {len(names)} landscapes (filled with main where identical); own entries {len(own)}, of which in main {len(affected) if v != 'main' else len(own)}")
    say(f"  configurations {cfgs}, runs {runs}, failed before the end {failed} ({100 * failed / runs:.1f}%), "
        f"of which missing seed files {missing}; duplicates removed {dups}")
    say(f"  landscapes with any failed run {r['landscapes_with_any_failed_run']}, over 10% failed {r['landscapes_over_10pct_failed']}, over 50% failed {r['landscapes_over_50pct_failed']}")
    for key in LEVELS + INFL:
        vals = [filled[k][key] for k in names if key in filled[k]]
        r["stats"][key] = {"n": len(vals), "median": med(vals), "mean": statistics.fmean(vals), "min": min(vals), "max": max(vals),
                           "positive": sum(x > 0 for x in vals)}
        s = r["stats"][key]
        say(f"  {key:20s} n={s['n']:2d} median {s['median']:+.3f} mean {s['mean']:+.3f} min {s['min']:+.3f} max {s['max']:+.3f} positive {s['positive']}")
    for b in BUDGETS:
        for key in DIFFS:
            kk = f"{key}_B{b}"
            vals = [filled[k][kk] for k in names if kk in filled[k]]
            if not vals:
                continue
            r["stats"][kk] = {"n": len(vals), "median": med(vals), "mean": statistics.fmean(vals), "min": min(vals), "max": max(vals),
                              "positive": sum(x > 0 for x in vals), "negative": sum(x < 0 for x in vals)}
            s = r["stats"][kk]
            say(f"  {kk:20s} n={s['n']:2d} median {s['median']:+.3f} mean {s['mean']:+.3f} min {s['min']:+.3f} max {s['max']:+.3f} positive {s['positive']} negative {s['negative']}")
    if v == "main":
        r["by_algorithm"] = {}
        for alg in ("PPO", "DQN", "SAC"):
            ks = [k for k in names if k.startswith(alg + "|")]
            r["by_algorithm"][alg] = {key: med([main[k][key] for k in ks]) for key in ("icc_all", "icc_topq_crossfit", "infl_k64_n1", "infl_k64_n3", "SHmRS1_B15", "frac_failed")}
            r["by_algorithm"][alg]["n"] = len(ks)
            r["by_algorithm"][alg]["SHmRS1_B15_positive"] = sum(main[k]["SHmRS1_B15"] > 0 for k in ks)
            a = r["by_algorithm"][alg]
            say(f"  {alg} (n={a['n']}): medians icc_all {a['icc_all']:.3f} crossfit {a['icc_topq_crossfit']:.3f} infl_k64_n1 {a['infl_k64_n1']:.3f} infl_k64_n3 {a['infl_k64_n3']:.3f} "
                f"SHmRS1_B15 {a['SHmRS1_B15']:+.3f} (positive {a['SHmRS1_B15_positive']}) frac_failed {a['frac_failed']:.3f}")
    else:
        r["changes_from_main"] = {}
        say(f"  changes from main on the {len(affected)} affected landscapes (variant minus main):")
        for key in ("icc_all", "icc_topq", "icc_topq_crossfit", "rank_t10", "infl_k64_n1", "infl_k64_n3", "infl_k16_n3", "SHmRS1_B15", "n2m1_B15"):
            ds = [(own[k][key] - main[k][key], k) for k in affected if key in own[k] and key in main[k]]
            if not ds:
                continue
            big = max(ds, key=lambda t: abs(t[0]))
            c = {"n": len(ds), "median": med([x for x, _ in ds]), "mean": statistics.fmean([x for x, _ in ds]), "max_abs": abs(big[0]), "max_abs_signed": big[0], "max_abs_landscape": big[1],
                 "moved_over_0.05": sum(abs(x) > 0.05 for x, _ in ds), "lower": sum(x < 0 for x, _ in ds), "higher": sum(x > 0 for x, _ in ds)}
            r["changes_from_main"][key] = c
            say(f"    {key:20s} n={c['n']:2d} median {c['median']:+.3f} mean {c['mean']:+.3f} largest {c['max_abs_signed']:+.3f} ({c['max_abs_landscape']}) moved by more than 0.05: {c['moved_over_0.05']}; lower {c['lower']}, higher {c['higher']}")
        ch = [(k, main[k]["n_cfg"], own[k]["n_cfg"], main[k]["frac_failed"], own[k]["frac_failed"]) for k in affected if own[k]["n_cfg"] != main[k]["n_cfg"]]
        r["configuration_count_changes"] = ch
        if ch:
            say(f"    landscapes whose configuration count changes: {len(ch)}")
            for k, c0, c1, f0, f1 in ch:
                say(f"      {k:22s} configurations {c0} -> {c1}; failed share {100 * f0:.1f}% -> {100 * f1:.1f}%")
    res["variants"][v] = r
    say()

say("per landscape, main variant: C, S, failed share, icc_all, icc_topq, crossfit, infl_k64_n1, infl_k64_n3, SHmRS1_B15")
for k in names:
    m = main[k]
    say(f"  {k:22s} {m['n_cfg']:4d} {m['n_seeds']:2d} {100 * m['frac_failed']:5.1f}% {m['icc_all']:.3f} {m['icc_topq']:.3f} {m['icc_topq_crossfit']:.3f} {m['infl_k64_n1']:+.3f} {m['infl_k64_n3']:+.3f} {m['SHmRS1_B15']:+.3f}")

# ---- facts about the main variant's landscapes, from the loader's notes
envs = sorted({k.split("|")[1] for k in names})
res["environments"] = envs
say()
say(f"distinct environments in the main variant: {len(envs)}")
say(f"evals_used: {dict(collections.Counter(note_int(main[k]['note'], 'evals_used') for k in names))}")
lt = {k: note_int(main[k]["note"], "longer_runs_truncated") for k in names}
say("landscapes with longer runs truncated to the common length: " + ", ".join(f"{k} {v}" for k, v in lt.items() if v))
over50 = sorted((main[k]["frac_failed"], k) for k in names if main[k]["frac_failed"] > 0.5)
say(f"landscapes with more than half of the runs failed before the end ({len(over50)}): " + ", ".join(f"{k} {100 * f:.1f}%" for f, k in over50))
over10 = sorted((main[k]["frac_failed"], k) for k in names if 0.1 < main[k]["frac_failed"] <= 0.5)
say(f"between 10% and 50% ({len(over10)}): " + ", ".join(f"{k} {100 * f:.1f}%" for f, k in over10))
res["over50_failed"] = [k for _, k in over50]
zero_same = [k for k in names if main[k]["icc_topq"] <= 0]
say(f"same-seeds top-quarter reliability zero in {len(zero_same)} of {len(names)} landscapes (main)")
res["icc_topq_zero_main"] = zero_same

# ---- Markdown tables for the appendix on HPO-RL-Bench (three decimals, as computed; no interval is computed)
V = res["variants"]
LAB = {"main": "Main", "floor_min": "Failed runs at the lowest finite return", "missing_failed": "Missing seed files counted as failed"}
md = []
md.append("| Quantity (median over the 38 landscapes unless marked) | " + " | ".join(LAB[v] for v in VARIANTS) + " |")
md.append("|---|---|---|---|")


def row(label, f):
    md.append(f"| {label} | " + " | ".join(f(V[v]) for v in VARIANTS) + " |")


row("Landscapes in which the variant can differ from the main one", lambda r: "n/a" if r["n_affected"] == 0 else f"{r['n_affected']} of 38")
row("Configurations; runs; runs failed before the last evaluation", lambda r: f"{r['configurations']:,}; {r['runs']:,}; {r['runs_failed_before_end']:,} ({100 * r['runs_failed_before_end'] / r['runs']:.1f}%)")
row("Landscapes with any failed run; with more than 10%; with more than 50%", lambda r: f"{r['landscapes_with_any_failed_run']}; {r['landscapes_over_10pct_failed']}; {r['landscapes_over_50pct_failed']}")
row("Reliability of one run, all configurations", lambda r: f"{r['stats']['icc_all']['median']:.3f}")
row("Reliability, top quarter, same seeds", lambda r: f"{r['stats']['icc_topq']['median']:.3f}")
row("Reliability, top quarter, cross-fitted", lambda r: f"{r['stats']['icc_topq_crossfit']['median']:.3f}")
row("One-seed ranking against truth (Spearman), at 10% of the evaluations", lambda r: f"{r['stats']['rank_t1']['median']:.3f}")
row("One-seed ranking against truth (Spearman), at the last evaluation", lambda r: f"{r['stats']['rank_t10']['median']:.3f}")
for k in (8, 16, 64):
    row(f"Inflation, best of {k}, on 1 / 3 / 5 seeds (gaps)", lambda r, k=k: " / ".join(f"{r['stats'][f'infl_k{k}_n{n}']['median']:.3f}" for n in (1, 3, 5)))
row("Inflation, best of 64, on 1 / 3 / 5 seeds: mean over landscapes (gaps)", lambda r: " / ".join(f"{r['stats'][f'infl_k64_n{n}']['mean']:.3f}" for n in (1, 3, 5)))
row("Landscapes with positive inflation, fewest over the nine search sizes", lambda r: f"{min(r['stats'][key]['positive'] for key in INFL)} of 38")
for b in BUDGETS:
    row(f"Successive halving minus one-seed random search at {b} runs: median; mean; landscapes positive", lambda r, b=b: f"{r['stats'][f'SHmRS1_B{b}']['median']:+.3f}; {r['stats'][f'SHmRS1_B{b}']['mean']:+.3f}; {r['stats'][f'SHmRS1_B{b}']['positive']} of {r['stats'][f'SHmRS1_B{b}']['n']}")
for n in (2, 3, 5):
    row(f"{n} seeds minus one seed at 15 runs: median; mean; landscapes negative", lambda r, n=n: f"{r['stats'][f'n{n}m1_B15']['median']:+.3f}; {r['stats'][f'n{n}m1_B15']['mean']:+.3f}; {r['stats'][f'n{n}m1_B15']['negative']} of {r['stats'][f'n{n}m1_B15']['n']}")
md2 = ["| Quantity | Failed runs at the lowest finite return: median change; largest change (landscape); landscapes moving by more than 0.05 | Missing seed files counted as failed: median change; largest change (landscape); landscapes moving by more than 0.05 |", "|---|---|---|"]
QL = (("icc_all", "Reliability, all configurations"), ("icc_topq_crossfit", "Reliability, top quarter, cross-fitted"), ("rank_t10", "One-seed ranking against truth, last evaluation"),
      ("infl_k16_n3", "Inflation, best of 16 on 3 seeds (gaps)"), ("infl_k64_n1", "Inflation, best of 64 on 1 seed (gaps)"), ("infl_k64_n3", "Inflation, best of 64 on 3 seeds (gaps)"),
      ("SHmRS1_B15", "Successive halving minus random search at 15 runs"), ("n2m1_B15", "2 seeds minus one seed at 15 runs"))
for key, label in QL:
    cells = []
    for v in ("floor_min", "missing_failed"):
        c = V[v]["changes_from_main"][key]
        cells.append(f"{c['median']:+.3f}; {c['max_abs_signed']:+.3f} ({c['max_abs_landscape'].replace('|', ' on ').replace('-v0', '').replace('-v1', '').replace('-v2', '')}); {c['moved_over_0.05']} of {c['n']}")
    md2.append(f"| {label} | " + " | ".join(cells) + " |")
md3 = ["| Algorithm | Landscapes | Reliability, all configurations | Reliability, top quarter, cross-fitted | Inflation, best of 64 on 1 seed (gaps) | Inflation, best of 64 on 3 seeds (gaps) | Successive halving minus random search at 15 runs: median; landscapes positive | Median share of runs failed before the last evaluation |", "|---|---|---|---|---|---|---|---|"]
for alg in ("PPO", "DQN", "SAC"):
    a = V["main"]["by_algorithm"][alg]
    md3.append(f"| {alg} | {a['n']} | {a['icc_all']:.3f} | {a['icc_topq_crossfit']:.3f} | {a['infl_k64_n1']:.3f} | {a['infl_k64_n3']:.3f} | {a['SHmRS1_B15']:+.3f}; {a['SHmRS1_B15_positive']} of {a['n']} | {100 * a['frac_failed']:.1f}% |")
say()
say("TABLE L1"); [say(x) for x in md]
say()
say("TABLE L2"); [say(x) for x in md2]
say()
say("TABLE L3"); [say(x) for x in md3]
res["table_L1_md"], res["table_L2_md"], res["table_L3_md"] = md, md2, md3
say()
say("two-decimal renderings, main variant medians: " + ", ".join(f"{key} {V['main']['stats'][key]['median']:.2f}" for key in ("icc_all", "icc_topq", "icc_topq_crossfit", "rank_t1", "rank_t10", "infl_k64_n1", "infl_k64_n3")))

open(OUT + ".log", "w").write("\n".join(lines) + "\n")
json.dump(res, open(OUT + ".json", "w"), indent=1)
