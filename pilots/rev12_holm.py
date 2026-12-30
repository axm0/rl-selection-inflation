"""The family of the Holm adjustment in Section 4.

Reads pilots/out/rev9_hier7.json (which itself reads the saved fits of rev7_hier.py) and, for two columns of Table A2,
pilots/out/rev7_hier.json. Nothing is refitted.

What was run. rev7_hier.py fixed 30 comparisons before its results were seen: five differences (Q1 to Q5) in each of
the six small-search cells, with Q4 = coverage without selection against the nominal 0.95. After the first outside
review, rev9_hier7.py added the same six Q4 comparisons against the exact normal-data baseline (0.9454 on three seeds,
0.9381 on five) and adjusted them in a second family of 30 in which they REPLACE the six tests against 0.95.
An earlier draft quoted the Q4 row from each family of 30, so 36 tests had been run and each printed result had been adjusted
for 30.

Three families are computed here, on 7 degrees of freedom (the paper's) and on 9 (the first reading):
  F30_nominal    the 30 comparisons fixed in advance (Q4 against 0.95)                    [rev9_hier7, family 1]
  F30_baseline   the same with Q4 against the normal baseline, 0.95 treated as never run  [rev9_hier7, family 2]
  F36            every test that was run: the 30 fixed in advance plus the six against the baseline (rows Q4b)
The family that the paper prints is F36. Checks: the two families of 30 must reproduce the saved adjusted p-values of
rev9_hier7.json exactly, and the 24 raw p-values that the two saved families share must be identical.

Table A2 has two columns that are not the 7-d.f. model: the environment bootstrap of the median and the model with the
algorithm as a second random effect. rev7_hier.json holds both intervals for coverage against 0.95; against the
baseline they are the same intervals shifted by the constant 0.95 - baseline(n), and the counts are printed here.

Also printed, from the same file: the mixed model's mean coverage without selection, its shortfall against the normal
baseline in points with its 95% interval (the quantity that the baseline test tests), per cell.

Run:  python -I pilots/rev12_holm.py
Writes pilots/out/rev12_holm.json and pilots/out/rev12_holm.log. CPU only, under a second. Edits no other file.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, sys
import numpy as np
sys.dont_write_bytecode = True

SRC = "pilots/out/rev9_hier7.json"; SRC7 = "pilots/out/rev7_hier.json"; OUT = "pilots/out/rev12_holm"
FAM_NOM = "as_fixed_in_rev7_hier (coverage without selection against 0.95)"
FAM_BASE = "coverage without selection against the normal-data baseline"
QN = {"Q1": "error: fresh at m = n against search-time", "Q2": "error: pooled against search-time", "Q3": "error: pooled against fresh",
      "Q4": "coverage without selection against the nominal 0.95", "Q4b": "coverage without selection against the normal baseline",
      "Q5": "coverage with against without selection"}
_lines = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s); _lines.append(s)


def holm(p):
    """Step-down Holm adjusted p-values."""
    p = np.asarray(p, float); order = np.argsort(p, kind="stable"); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def summarise(labels, cells, p, adj, excl):
    out = {}
    for q in QN:
        ix = [i for i, l in enumerate(labels) if l == q]
        if not ix: continue
        srt = sorted(ix, key=lambda i: adj[i])
        out[q] = {"cells_tested": len(ix), "interval_excludes_zero": int(sum(excl[i] for i in ix)), "holm_below_0.05": int(sum(adj[i] < 0.05 for i in ix)),
                  "p_holm_sorted": [float(adj[i]) for i in srt], "cells_sorted_by_p_holm": [cells[i] for i in srt], "p_raw_by_cell": {cells[i]: float(p[i]) for i in ix},
                  "p_holm_by_cell": {cells[i]: float(adj[i]) for i in ix}}
    return out


def main():
    H = json.load(open(SRC)); res = {"source": SRC, "normal_baseline": H["normal_baseline"], "families": {}, "checks": {}}
    for df in ("7", "9"):
        A = H["families"][FAM_NOM][df]["rows"]; B = H["families"][FAM_BASE][df]["rows"]; assert len(A) == 30 and len(B) == 30
        assert [r["name"] for r in A] == [r["name"] for r in B]
        cell = lambda r: f"{r['k']}|{r['n']}"; excl = lambda r: bool(r["lo"] > 0 or r["hi"] < 0)
        shared_same = all(a["p"] == b["p"] for a, b in zip(A, B) if a["q"] != "Q4"); assert shared_same
        assert all(a["p"] != b["p"] for a, b in zip(A, B) if a["q"] == "Q4")
        fams = {}
        # the two saved families of 30
        for tag, rows, lab4 in (("F30_nominal", A, "Q4"), ("F30_baseline", B, "Q4b")):
            labels = [lab4 if r["q"] == "Q4" else r["q"] for r in rows]; p = np.array([r["p"] for r in rows]); adj = holm(p)
            assert np.allclose(adj, [r["p_holm"] for r in rows], rtol=0, atol=1e-12), f"{tag}, {df} d.f.: saved Holm p-values of rev9_hier7.json do not reproduce"
            fams[tag] = {"size": len(rows), "by_difference": summarise(labels, [cell(r) for r in rows], p, adj, [excl(r) for r in rows])}
        # every test that was run: 30 + the six baseline tests
        rows36 = A + [r for r in B if r["q"] == "Q4"]; labels = [r["q"] for r in A] + ["Q4b"] * 6; assert len(rows36) == 36
        p = np.array([r["p"] for r in rows36]); adj = holm(p)
        fams["F36"] = {"size": 36, "by_difference": summarise(labels, [cell(r) for r in rows36], p, adj, [excl(r) for r in rows36])}
        res["families"][df] = fams
        res["checks"][df] = {"saved_holm_p_of_both_families_of_30_reproduced": True, "the_24_shared_raw_p_identical": bool(shared_same)}
        log(f"\n## {df} degrees of freedom: cells of six with a Holm-adjusted p below 0.05, by family (adjusted p, smallest to largest)\n")
        log("| Difference | interval excludes zero | family of 30, Q4 against 0.95 | family of 30, Q4 against the baseline | family of 36: every test run |")
        log("|---|---|---|---|---|")
        for q, nm in QN.items():
            cellsof = []
            for tag in ("F30_nominal", "F30_baseline", "F36"):
                s = fams[tag]["by_difference"].get(q)
                cellsof.append("not in this family" if s is None else f"{s['holm_below_0.05']} of 6 ({', '.join('%.4f' % x for x in s['p_holm_sorted'])})")
            ez = next(fams[t]["by_difference"][q]["interval_excludes_zero"] for t in ("F36",))
            log(f"| {q} {nm} | {ez} | " + " | ".join(cellsof) + " |")
        if df == "7":
            # the tested quantity of the baseline test: the model's mean coverage and its shortfall against the baseline
            cov = []
            for a, b in zip(A, B):
                if a["q"] != "Q4": continue
                base = H["normal_baseline"][str(a["n"])]
                assert abs((a["mu"] + 0.95 - base) - b["mu"]) < 1e-12
                cov.append({"cell": cell(a), "k": a["k"], "n": a["n"], "model_mean_coverage": a["mu"] + 0.95, "normal_baseline": base, "shortfall_points": -100 * b["mu"],
                            "shortfall_interval_points": [-100 * b["hi"], -100 * b["lo"]], "shortfall_against_0.95_points": -100 * a["mu"], "p_raw_baseline": b["p"], "p_raw_nominal": a["p"]})
            res["coverage_without_selection_model_mean"] = cov
            sp = [c["shortfall_points"] for c in cov]; mc = [c["model_mean_coverage"] for c in cov]
            res["coverage_summary"] = {"shortfall_points_min": min(sp), "shortfall_points_max": max(sp), "model_mean_coverage_min": min(mc), "model_mean_coverage_max": max(mc)}
            log("\n## 7 degrees of freedom: the model's mean coverage without selection and its shortfall against the normal baseline (the tested quantity)\n")
            log("| Search | Seeds | model mean coverage | normal baseline | shortfall, points [95% interval] | raw p | Holm p in the family of 36 |")
            log("|---|---|---|---|---|---|---|")
            s36 = fams["F36"]["by_difference"]["Q4b"]["p_holm_by_cell"]
            for c in cov:
                log(f"| best of {c['k']} | {c['n']} | {c['model_mean_coverage']:.3f} | {c['normal_baseline']:.4f} | {c['shortfall_points']:.1f} [{c['shortfall_interval_points'][0]:.1f}, {c['shortfall_interval_points'][1]:.1f}] | {c['p_raw_baseline']:.4f} | {s36[c['cell']]:.4f} |")
            log(f"\nshortfall of the model mean against the baseline: {min(sp):.1f} to {max(sp):.1f} points; model mean coverage {min(mc):.3f} to {max(mc):.3f}")
    # the two columns of Table A2 that do not come from the 7-d.f. model: the environment bootstrap of the median and the
    # version with the algorithm as a second random effect (bootstrap-t), both saved in rev7_hier.json against 0.95.
    # Against the baseline the same intervals are shifted by the constant 0.95 - baseline(n).
    Q7 = json.load(open(SRC7))["quantities"]; A = H["families"][FAM_NOM]["7"]["rows"]; other = {}
    for q in QN:
        env = m3 = 0; rows_q = [r for r in A if r["q"] == ("Q4" if q == "Q4b" else q)]; ivs = []
        for r in rows_q:
            sh = (0.95 - H["normal_baseline"][str(r["n"])]) if q == "Q4b" else 0.0; e = Q7[r["name"]]
            eb = [e["median_envboot"][1] + sh, e["median_envboot"][2] + sh]; b3 = [e["M3"]["boot_t"][0] + sh, e["M3"]["boot_t"][1] + sh]
            env += int(eb[0] > 0 or eb[1] < 0); m3 += int(b3[0] > 0 or b3[1] < 0); ivs.append({"cell": f"{r['k']}|{r['n']}", "median_envboot": eb, "M3_boot_t": b3})
        other[q] = {"environment_bootstrap_of_the_median_excludes_zero": env, "algorithm_second_random_effect_excludes_zero": m3, "intervals": ivs}
    res["table_A2_other_columns"] = other
    log("\n## Table A2, the two columns that are not the 7-d.f. model: cells of six whose interval excludes zero\n")
    log("| Difference | environment bootstrap of the median | algorithm as a second random effect (bootstrap-t) |"); log("|---|---|---|")
    for q, nm in QN.items(): log(f"| {q} {nm} | {other[q]['environment_bootstrap_of_the_median_excludes_zero']} | {other[q]['algorithm_second_random_effect_excludes_zero']} |")
    f7 = res["families"]["7"]["F36"]["by_difference"]; f9 = res["families"]["9"]["F36"]["by_difference"]
    res["printed_in_paper_v9"] = {"family": "F36", "family_size": 36, "df": 7,
                                  "table_A2_holm_column": {q: f7[q]["holm_below_0.05"] for q in ("Q1", "Q2", "Q3", "Q4b", "Q5")},
                                  "nominal_0.95_holm_below_0.05_descriptive": f7["Q4"]["holm_below_0.05"],
                                  "nine_df_holm_column": {q: f9[q]["holm_below_0.05"] for q in ("Q1", "Q2", "Q3", "Q4b", "Q4", "Q5")}}
    log("\n## What the paper prints: the family of 36 on 7 degrees of freedom\n")
    for q in ("Q1", "Q2", "Q3", "Q4b", "Q4", "Q5"):
        s = f7[q]; log(f"{q} {QN[q]}: {s['holm_below_0.05']} of 6 below 0.05; adjusted p {s['p_holm_sorted'][0]:.4f} to {s['p_holm_sorted'][-1]:.4f}; cells in that order: {', '.join(s['cells_sorted_by_p_holm'])}")
    log("on 9 degrees of freedom, family of 36: " + "; ".join(f"{q} {f9[q]['holm_below_0.05']} of 6 ({f9[q]['p_holm_sorted'][0]:.4f} to {f9[q]['p_holm_sorted'][-1]:.4f})" for q in ("Q1", "Q2", "Q3", "Q4b", "Q4", "Q5")))
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".log", "w").write("\n".join(_lines) + "\n")
    print(f"wrote {OUT}.json and {OUT}.log")


if __name__ == "__main__":
    main()
