"""How much the paper's numbers move between replicate runs of the Monte Carlo scripts.

    python -I -B pilots/rev13_replicates.py TREE0 TREE1 TREE2 [...]      -> pilots/out/rev13_replicates.{json,log}

TREE0 is this repository (the saved outputs, each script's own seeds). TREE1, TREE2, ... are copies of it in which the
Monte Carlo scripts were run again through pilots/rev13_seedrun.py with offsets 1, 2, ... (independent random streams
for seed draws, tie keys and bootstrap resamples). For every tree, part A of verify/verify_paper.py recomputes every
number of the paper from that tree's result files; this script puts the recomputed values side by side.

Per check: the values of the runs, their standard deviation (the Monte Carlo standard error of one run's value), and
whether all runs round to the same value at the precision the paper prints. Per table or section: the number of
checks, how many differ between runs at the printed precision, and the largest standard deviation. A check whose
value is identical in all trees (to 1e-12) is counted as not Monte Carlo: its script was not rerun, or it is exact.
The trees themselves are not part of the release (90 MB each); the per-check values are in the JSON.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, math, re, subprocess, sys, tempfile

OUT = "pilots/out/rev13_replicates"


def dump(tree):
    f = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
    r = subprocess.run([sys.executable, "-I", "-B", _os.path.join(_paths.REPO, "verify", "verify_paper.py"), "--part", "A", "--results", tree, "--dump", f], capture_output=True, text=True)
    rows = json.load(open(f)); _os.unlink(f); return {x["id"]: x for x in rows}, r.stdout.strip().split("\n")[-2:]


def group(where):
    m = re.match(r"(Table [A-G]?\d+|Tables [A-G]?\d+ (?:and|to) [A-G]?\d+|Section \d(?:\.\d)?|Appendix [A-I]|Abstract)", where)
    return m.group(1) if m else "other"


def decimals(s):
    s = s.strip().lstrip("+-").rstrip("%"); return len(s.split(".")[1]) if "." in s else 0


def main():
    trees = [_os.path.abspath(t) for t in sys.argv[1:]]; assert len(trees) >= 2, "give the repository and at least one replicate tree"
    log = open(OUT + ".log", "w"); say = lambda *a: (print(*a), log.write(" ".join(str(x) for x in a) + "\n"))
    D = []
    for i, t in enumerate(trees):          # the trees are named by their position, not by their path, so that the log holds no local path
        d, tail = dump(t); D.append(d); say(f"run {i + 1}{' (this repository)' if i == 0 else ' (replicate tree)'}: {len(d)} checks of part A; " + " | ".join(tail))
    checks = {}; last = None
    for cid, x in D[0].items():
        where = x["where"]
        if where.startswith("..."): where = (last or "other") + " " + where      # a continuation label belongs to the group of the label before it
        else: last = group(where)
        g = last if x["where"].startswith("...") else group(where)
        try: vals = [float(d[cid]["got"]) for d in D]
        except (KeyError, ValueError): continue
        if not all(math.isfinite(v) for v in vals): continue
        dec = decimals(x["paper"]); mean = sum(vals) / len(vals); sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
        checks[cid] = {"group": g or "other", "where": x["where"], "paper": x["paper"], "values": vals, "sd": sd, "monte_carlo": max(vals) - min(vals) > 1e-12,
                       "same_at_printed_precision": len({f"{v:.{dec}f}" for v in vals}) == 1, "sd_in_units_of_last_digit": sd * 10 ** dec}
    G = {}
    for cid, c in checks.items():
        g = G.setdefault(c["group"], {"checks": 0, "monte_carlo": 0, "differ_at_printed_precision": 0, "largest_sd": 0.0, "largest_sd_in_units_of_last_digit": 0.0, "differ": []})
        g["checks"] += 1
        if c["monte_carlo"]:
            g["monte_carlo"] += 1; g["largest_sd"] = max(g["largest_sd"], c["sd"]); g["largest_sd_in_units_of_last_digit"] = max(g["largest_sd_in_units_of_last_digit"], c["sd_in_units_of_last_digit"])
            if not c["same_at_printed_precision"]: g["differ_at_printed_precision"] += 1; g["differ"].append(cid)
    say(f"\n{len(checks)} numeric checks; {sum(c['monte_carlo'] for c in checks.values())} differ between the runs; {sum(not c['same_at_printed_precision'] for c in checks.values())} differ at the precision the paper prints\n")
    say("| Table or section | checks | Monte Carlo | differ at the printed precision | largest SD between runs | the same in units of the last printed digit |"); say("|---|---|---|---|---|---|")
    for g in sorted(G): x = G[g]; say(f"| {g} | {x['checks']} | {x['monte_carlo']} | {x['differ_at_printed_precision']} | {x['largest_sd']:.4g} | {x['largest_sd_in_units_of_last_digit']:.2f} |")
    say("\nChecks that differ at the printed precision (id: paper | runs | label):")
    for cid, c in checks.items():
        if not c["same_at_printed_precision"]: say(f"  {cid}: {c['paper']} | " + ", ".join(f"{v:g}" for v in c["values"]) + f" | {c['where'][:150]}")
    json.dump({"trees": len(trees), "checks": checks, "groups": G}, open(OUT + ".json", "w"), indent=1); log.close()


if __name__ == "__main__":
    main()
