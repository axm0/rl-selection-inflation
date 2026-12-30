"""The mixed-model intervals and the Holm adjustment of Section 4 on 7 degrees of freedom.

Reads pilots/out/rev7_hier.json only (the saved fits of rev7_hier.py: for each of the 30 quantities the REML estimate
mu and its standard error se under model M2, environment random and algorithm fixed). Nothing is refitted: only the
reference distribution changes. rev7_hier.py used Student-t on 9 degrees of freedom (10 environments - 1); with three
fixed algorithm means the design leaves 10 - 3 = 7 (a point raised in a review of an earlier draft).

Computed here, all from (mu, se):
  interval   mu +- t(0.975, 7) se;  p = 2 P(T_7 > |mu / se|)
  Holm       step-down adjusted p-values in ONE family: the 30 comparisons (5 differences x 6 small-search cells) that
             rev7_hier.py fixed before its results were seen.
  variant    the same with the fourth difference (coverage without selection) taken against the exact normal-data
             baseline instead of the nominal 0.95: mu' = mu + 0.95 - b(n), b(n) = coverage of an exact t-interval on n
             normal seeds for the mean of 30 further seeds (0.9454 for n = 3, 0.9381 for n = 5; rev9_baselines.py).
  width      the 7-d.f. interval's width over the width of the environment-resampled interval of the median (saved).
For comparison the same counts on 9 degrees of freedom are recomputed and must reproduce rev7_hier.log.

Run from the project root:  python -I pilots/rev9_hier7.py
Writes pilots/out/rev9_hier7.json and pilots/out/rev9_hier7.log. CPU only, under a second.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, math, re, sys
import numpy as np
from scipy import stats
sys.dont_write_bytecode = True

SRC = "pilots/out/rev7_hier.json"; OUT = "pilots/out/rev9_hier7"
CELLS = [(k, n) for k in (4, 8, 16) for n in (3, 5)]
QN = {"Q1": "error: fresh at m = n against search-time", "Q2": "error: pooled against search-time", "Q3": "error: pooled against fresh",
      "Q4": "coverage without selection against the reference", "Q5": "coverage with against without selection"}
_lines = []


def log(*a):
    s = " ".join(str(x) for x in a); print(s); _lines.append(s)


def normal_baseline(n, truth=30):
    """Coverage of an exact 95% t-interval on n normal seeds for the mean of `truth` further seeds."""
    return float(1 - 2 * stats.t.sf(stats.t.ppf(0.975, n - 1) / math.sqrt(1 + n / truth), n - 1))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def main():
    d = json.load(open(SRC)); Q = d["quantities"]; names = list(Q); assert len(names) == 30
    rows = []
    for name in names:
        q = name.split()[0]; m = re.search(r"best of (\d+)(?: on (\d+))?", name); k = int(m.group(1))
        n = int(m.group(2)) if m.group(2) else int(re.search(r"n = (\d+)", name).group(1)) if "n = " in name else int(re.search(r"(?:fresh|pooled)(\d+)", name).group(1))
        mu, se = Q[name]["M2"]["mu"], Q[name]["M2"]["se"]; eb = Q[name]["median_envboot"]
        rows.append({"name": name, "q": q, "k": k, "n": n, "mu": mu, "se": se, "envboot": eb, "m3_boot_t": Q[name]["M3"]["boot_t"], "p9_saved": Q[name]["M2"]["p_wald"]})
    assert sorted((r["k"], r["n"]) for r in rows if r["q"] == "Q1") == sorted(CELLS)
    base = {n: normal_baseline(n) for n in (3, 5)}
    log(f"exact normal-data baseline for coverage against a 30-seed truth: n = 3: {base[3]:.4f}, n = 5: {base[5]:.4f}")

    res = {"source": SRC, "normal_baseline": base, "families": {}}
    for fam, shift in (("as_fixed_in_rev7_hier (coverage without selection against 0.95)", False), ("coverage without selection against the normal-data baseline", True)):
        out = {}
        for df in (9, 7):
            tq = stats.t.ppf(0.975, df); mus = []; ses = []
            for r in rows:
                mu = r["mu"] + (0.95 - base[r["n"]] if (shift and r["q"] == "Q4") else 0.0); mus.append(mu); ses.append(r["se"])
            mus, ses = np.array(mus), np.array(ses); p = 2 * stats.t.sf(np.abs(mus / ses), df); ph = holm(p); lo, hi = mus - tq * ses, mus + tq * ses
            if df == 9 and not shift: assert np.allclose(p, [r["p9_saved"] for r in rows], atol=1e-9), "9-d.f. p-values do not reproduce rev7_hier.json"
            width = (hi - lo) / np.array([r["envboot"][2] - r["envboot"][1] for r in rows])
            tab = [{"name": r["name"], "q": r["q"], "k": r["k"], "n": r["n"], "mu": float(mu), "se": float(s), "lo": float(a), "hi": float(b), "p": float(pp), "p_holm": float(h), "width_ratio": float(w)}
                   for r, mu, s, a, b, pp, h, w in zip(rows, mus, ses, lo, hi, p, ph, width)]
            counts = {q: {"interval_excludes_zero": int(sum((t["lo"] > 0 or t["hi"] < 0) for t in tab if t["q"] == q)), "holm_below_0.05": int(sum(t["p_holm"] < 0.05 for t in tab if t["q"] == q)),
                          "largest_holm_p": float(max(t["p_holm"] for t in tab if t["q"] == q)), "smallest_holm_p": float(min(t["p_holm"] for t in tab if t["q"] == q))} for q in QN}
            out[str(df)] = {"t_quantile": float(tq), "rows": tab, "counts": counts, "width_ratio_median_30": float(np.median(width)), "width_ratio_range_30": [float(width.min()), float(width.max())],
                            "width_ratio_q5_rows": [float(t["width_ratio"]) for t in tab if t["q"] == "Q5"]}
        res["families"][fam] = out
        log(f"\n## Family of 30: {fam}")
        for df in (9, 7):
            o = out[str(df)]
            log(f"\n### {df} degrees of freedom (t quantile {o['t_quantile']:.3f}); interval width over the environment-resampled interval of the median: median over the 30 quantities {o['width_ratio_median_30']:.2f} "
                f"(range {o['width_ratio_range_30'][0]:.2f} to {o['width_ratio_range_30'][1]:.2f}); the six 'with against without selection' rows: " + ", ".join("%.2f" % x for x in o["width_ratio_q5_rows"]))
            log("| Difference | cells of 6 whose interval excludes zero | cells of 6 with Holm-adjusted p < 0.05 (family of 30) | Holm-adjusted p, smallest to largest over the six cells |")
            log("|---|---|---|---|")
            for q, nm in QN.items():
                c = o["counts"][q]; log(f"| {q} {nm} | {c['interval_excludes_zero']} | {c['holm_below_0.05']} | {c['smallest_holm_p']:.4f} to {c['largest_holm_p']:.4f} |")
        log("\n### 7 degrees of freedom, every quantity: mean [95% interval]; p; Holm-adjusted p")
        log("| Quantity | mean [95% interval, 7 d.f.] | p | Holm p | 9 d.f. interval (rev7_hier) |")
        log("|---|---|---|---|---|")
        for t7, t9 in zip(out["7"]["rows"], out["9"]["rows"]):
            log(f"| {t7['name']} | {t7['mu']:+.3f} [{t7['lo']:+.3f}, {t7['hi']:+.3f}] | {t7['p']:.4f} | {t7['p_holm']:.3f} | [{t9['lo']:+.3f}, {t9['hi']:+.3f}] |")
    json.dump(res, open(OUT + ".json", "w"), indent=1)
    open(OUT + ".log", "w").write("\n".join(_lines) + "\n")


if __name__ == "__main__":
    main()
