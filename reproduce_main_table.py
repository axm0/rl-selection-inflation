#!/usr/bin/env python3
"""One command for the paper's two inflation tables (Tables 2 and 3) from the public data.

    python reproduce_main_table.py              # about 25 minutes on a laptop
    python reproduce_main_table.py --quick      # about 4 minutes: skips the two long steps and uses their shipped outputs
    python reproduce_main_table.py --workers 1  # one worker process instead of two (results do not depend on it)

Table 2 is the inflation of a tuned winner's search-time score in pooled seed standard deviations, measured and
predicted by the formula; Table 3 is the same inflation in the winner's own standard errors, which is where the
"0.3 to 1.0 standard errors" of the abstract comes from.

Steps, one process at a time, with the interpreter that runs this file:
  1. data/fetch.py             downloads what is missing of ARLBench and Risk-Aware ARLBench (116 MB) and checks
                               every file against the SHA-256 manifests
  2. pilots/rev7_inflation.py  Table 2, ARLBench, formula columns (6 min; skipped with --quick)
  3. pilots/rev6_units.py      Table 3, ARLBench columns (3 min)
  4. pilots/rev13_precise.py   Tables 2 and 3, Risk-Aware ARLBench columns (16 min; skipped with --quick)
  5. pilots/rev13_ranges.py    the ranges of the Risk-Aware ARLBench columns of Table 2 (10 s)
  6. pilots/rev14_arlbench_exact.py   Table 2, ARLBench, measured column, without random numbers (20 s)
  7. verify/verify_paper.py    part A: every printed entry of Tables 2 and 3 is recomputed from the files just
                               written and set beside the value printed in the paper

Steps 2 to 6 overwrite their saved outputs in pilots/out/. Each script fixes its random seeds, so the regenerated
JSON files should equal the shipped ones; the script says for each whether they do (the logs differ in their run
times). Exit status 0 if every entry of the two tables is reproduced. Needs the packages of env/requirements.txt.
"""
import hashlib, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
QUICK = "--quick" in sys.argv
WORKERS = sys.argv[sys.argv.index("--workers") + 1] if "--workers" in sys.argv else "2"
STEPS = [("pilots/rev7_inflation.py", ["rl12", "RL-1,RL-2", WORKERS], ["rev7_inflation_rl12.json"], True),
         ("pilots/rev6_units.py", [WORKERS], ["rev6_units.json"], False),
         ("pilots/rev13_precise.py", [], ["rev13_precise.json"], True),
         ("pilots/rev13_ranges.py", [], ["rev13_ranges.json"], False),
         ("pilots/rev14_arlbench_exact.py", [], ["rev14_arlbench_exact.json"], False)]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


def run(args, quiet=False, show=None, may_fail=False):
    t = time.time(); print("\n$ python " + " ".join(show or args), flush=True)
    r = subprocess.run([sys.executable, "-I", "-B"] + args, cwd=HERE, stdout=subprocess.DEVNULL if quiet else None)
    print(f"  finished in {time.time() - t:.0f} s, exit status {r.returncode}", flush=True)
    if r.returncode and not may_fail: sys.exit(f"stopped: {args[0]} failed")


def main():
    t0 = time.time(); run(["data/fetch.py"]); same = []
    for script, args, outs, long_step in STEPS:
        if QUICK and long_step: print(f"\n(--quick: {script} skipped, its shipped output is used)"); continue
        before = {o: sha(os.path.join(HERE, "pilots", "out", o)) for o in outs}
        run([script] + args, quiet=True)
        for o in outs: same.append((o, before[o] == sha(os.path.join(HERE, "pilots", "out", o))))
    dump = os.path.join(tempfile.mkdtemp(), "checks.json")
    run(["verify/verify_paper.py", "--part", "A", "--dump", dump], quiet=True, show=["verify/verify_paper.py", "--part", "A", "--dump", "<temporary file>"], may_fail=True)      # a failure elsewhere in the paper must not hide these tables
    rows = [r for r in json.load(open(dump)) if r["id"].startswith(("T3.", "T4."))]       # ids T3.* are Table 2, T4.* are Table 3
    print("\nTables 2 and 3: value printed in the paper, value recomputed from the files in pilots/out/\n")
    where = ""
    for r in rows:
        where = r["where"] if not r["where"].startswith("...") else where.split(":")[0] + " " + r["where"]
        print(f"  {r['status']:5s} {r['paper']:>10s} {r['got']:>12s}   {where}")
    bad = [r for r in rows if r["status"] != "PASS"]
    print("\nRegenerated result files against the shipped ones:")
    for o, eq in same: print(f"  pilots/out/{o}: {'identical' if eq else 'DIFFERENT (see docs/reproducing.md, Limits, and Table A7 of the paper)'}")
    print(f"\nTables 2 and 3: {len(rows) - len(bad)} of {len(rows)} printed entries reproduced{' (--quick: two steps used shipped outputs)' if QUICK else ''}; {time.time() - t0:.0f} s in all")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
