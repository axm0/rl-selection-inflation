"""Table F3: Monte Carlo error of each entry, from the saved per-landscape values.

    python -I -B pilots/rev13_f2_mc.py        -> pilots/out/rev13_f2_mc.{json,log}      (seconds; no data needed)

Table F3 is the median over landscapes of (reported improvement - held-out improvement) / reported improvement, over
the landscapes with a positive reported improvement (third_implementation/a6_default_<dataset>_s1.json holds, per
landscape, both improvements with their Monte Carlo standard errors). Here every landscape's two improvements are
redrawn from normal distributions with those standard errors, independently, 4,000 times, and the table entry is
recomputed each time. The standard deviation of the redrawn entries is the Monte Carlo error of the entry. The two
improvements of a landscape share their repetitions, so independent redraws are a rough guide and not an exact
standard error. The last band has small denominators and is the only one with an error above 0.01.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json
import numpy as np

OUT = "pilots/out/rev13_f2_mc"; B = 4000; BANDS = ("q50", "q75", "q80_90", "q90", "q90_100")


def entry(dn, dt): return float(np.nanmedian((dn - dt) / np.where(dn > 0, dn, np.nan)))


def main():
    log = open(OUT + ".log", "w"); say = lambda *a: (print(*a), log.write(" ".join(str(x) for x in a) + "\n"))
    say(f"rev13_f2_mc.py  numpy {np.__version__}; {B} redraws per entry"); res = {}
    for ci, coll in enumerate(("RL-1", "RL-2")):
        D = json.load(open(f"third_implementation/a6_default_{coll}_s1.json")); names = sorted(D)
        for bi, band in enumerate(BANDS):
            for n in (3, 5):
                rng = np.random.default_rng([1340, ci, bi, n])
                dn = np.array([D[x]["cells"][f"{band}|16|{n}|d_naive"] for x in names], float); dt = np.array([D[x]["cells"][f"{band}|16|{n}|d_true"] for x in names], float)
                sims = np.array([entry(dn[:, 0] + rng.normal(0, dn[:, 1]), dt[:, 0] + rng.normal(0, dt[:, 1])) for _ in range(B)])
                r = {"value": entry(dn[:, 0], dt[:, 0]), "redraw_sd": float(sims.std(ddof=1)), "redraw_2.5": float(np.percentile(sims, 2.5)), "redraw_97.5": float(np.percentile(sims, 97.5)), "landscapes_with_positive_improvement": int((dn[:, 0] > 0).sum())}
                res[f"{coll}|{band}|{n}"] = r
                say(f"{coll} {band:8s} n={n}: {r['value']:.3f}  redraw SD {r['redraw_sd']:.3f}  [{r['redraw_2.5']:.2f}, {r['redraw_97.5']:.2f}]  landscapes {r['landscapes_with_positive_improvement']}")
    other = max(v["redraw_sd"] for k, v in res.items() if "q90_100" not in k); last = [res[f"{c}|q90_100|{n}"]["redraw_sd"] for c in ("RL-1", "RL-2") for n in (3, 5)]
    say(f"\nlargest redraw SD outside the last band: {other:.4f}; in the last band: {min(last):.3f} to {max(last):.3f}")
    json.dump({"settings": {"B": B, "seed": 1340}, "entries": res, "largest_sd_other_bands": other, "sd_last_band": last}, open(OUT + ".json", "w"), indent=1); log.close()


if __name__ == "__main__":
    main()
