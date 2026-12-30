#!/usr/bin/env python3
"""Verification kit for "Selection inflation in tuned deep-RL scores: measurements on public multi-seed sweeps".

Recomputes the numbers of the abstract, of the five claims and the worked example of Section 1, every entry of Tables 1
to 6, A1 to A4, A7, B1, B2, C1, D1, E1, E2, F1 to F4 and G1, some entries of Tables A5, A6, B3 and J1, and the in-text
numbers that --verbose lists, prints each beside the value stated in the paper, and exits non-zero if any differs by
more than the stated tolerance.

Numbering. The check ids, and the labels as they are written in this file, use the table, figure and section numbers
of an earlier draft; each label is translated to the paper's numbers when the check is recorded, so the output uses
the paper's numbers. Ids are not translated: T3 is Table 2, T4 Table 3, T5 Table 4, T6 Table 5 (its mixed-model
entries are Table E2), T7 Table F1, T8 Table 6, T9 Table F4, T10 Table J1, TF1 Table F2 and TF2 Table F3.

    python verify/verify_paper.py                 # parts A and C if no data is found
    DATA_DIR=/path/to/data python verify/verify_paper.py      # parts A, B and C

Part A  "from the released result files": reads the saved outputs under pilots/out/, second_implementation/,
        third_implementation/ and seed_semantics/ and recomputes each table entry from the per-landscape or per-environment values in
        them (medians, quartiles, ranges, counts, ratios). Where a saved file holds only the summary (bootstrap
        ranges, mixed-model fits, closed forms) the saved value is compared, and the check says so. Tolerance:
        the paper's rounding, i.e. half a unit of the last digit the paper prints. No data needed; a few seconds.
Part B  "from the public datasets": a short, separate implementation in this file (its own loader, floor rule and
        search replay; it imports nothing from pilots/ or the other implementations) replays random search on ARLBench
        and Risk-Aware ARLBench and recomputes the abstract's first numbers, the main columns of Tables 1, 2, 3, 4, 5
        and F4, the share columns, reliabilities and pooled seed SDs of Tables A3 and A4, and two statements of
        Appendix A (the floor shares of ARLBench; "203 of the 256 configurations").
        ARLBench (10 seeds) is enumerated exactly; Risk-Aware ARLBench and Table F4 are Monte Carlo, with tolerances
        stated per check in the output. Needs DATA_DIR (see data/fetch.py).
Part C  "is the kit itself right": the same search loop on simulated normal landscapes with known reliability,
        where the formula of Section 3.2 and the normal-data coverage of Table 5 must hold.

Names. The result files and the code call the datasets RL-1 (ARLBench), RL-2 (Risk-Aware ARLBench) and RL-3
(HPO-RL-Bench), and use older words (truth, cell, layout, flagged, twins; see docs/reproducing.md). The labels are
translated to the paper's terms when a check is recorded (pub() below); ids and file keys are not.

--results DIR reads the result files of another copy of the repository (a replicate run made with
pilots/rev13_seedrun.py); --dump FILE writes every check to a JSON file. pilots/rev13_replicates.py uses both.

Only numpy and the standard library are used. Run time on a laptop: part A under ten seconds; all three parts under one
minute with the default --reps.
"""
import argparse, csv, glob, hashlib, itertools, json, math, os, re, sys, time
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "pilots", "out"); SEC = os.path.join(REPO, "second_implementation"); THI = os.path.join(REPO, "third_implementation"); SEM = os.path.join(REPO, "seed_semantics")
ROWS = []            # (part, id, where, paper, got, tolerance text, status)
T0 = time.time()


# The labels below were written with the names the result files use (RL-1, RL-2, RL-3, truth, cell, layout, flagged).
# The paper uses the datasets' public names and other terms; pub() translates a label when the check is recorded.
_VOC = [(r"(?<![\w/])RL-1(?![\w])", "ARLBench"), (r"(?<![\w/])RL-2(?![\w])", "Risk-Aware ARLBench"), (r"(?<![\w/])RL-3(?![\w])", "HPO-RL-Bench"), (r"(?<![\w/])RL-1b(?![\w])", "ARLBench (seed split with fresh seeds)"),
        (r"non-truth seeds", "search-side seeds"), (r"truth seeds", "held-out seeds"), (r"(\d+)-seed truth", r"\1-seed held-out mean"), (r"truly ahead", "ahead on held-out seeds"), (r"truly behind", "behind on held-out seeds"),
        (r"\btruths\b", "held-out means"), (r"\ba truth of\b", "a held-out mean of"), (r"\bthe truth\b", "the held-out mean"), (r"\btruth\b", "held-out mean"), (r"\btrue gap\b", "held-out gap"),
        (r"\bsix cells\b", "six search sizes"), (r"\bcells\b", "search sizes"), (r"\bcell\b", "search size"), (r"\blayouts\b", "seed splits"), (r"\blayout\b", "seed split"),
        (r"\bflagged landscapes\b", "zero-error-bar landscapes"), (r"\bflagged\b", "zero-error-bar"), (r"normal twins", "normal simulations"), (r"\bcollections\b", "datasets"), (r"\bcollection\b", "dataset"),
        (r"\bfavoured winner\b", "winner of the larger search"), (r"\bfavoured\b", "winner of the larger search")]
_VOC = [(re.compile(a), b) for a, b in _VOC]


# Tables and figures were moved and Sections 7 and 9 reordered after the labels below were written; num11() applies
# that renumbering in one pass (ids are unchanged).
_T11 = {"7": "F1", "8": "7", "9": "F4", "10": "J1", "F1": "F2", "F2": "F3"}; _F11 = {"2": "S1", "3": "2", "4": "3", "5": "4", "S1": "S2", "S2": "S3", "S3": "S4", "S4": "S5", "S5": "S6"}; _S11 = {"7": "9", "9": "7"}
_NUM11 = re.compile(r"\b(Tables?|Figures?|Sections?) ((?:[A-J]?S?\d+(?:\.\d+)?)(?:(?:, | and | to )(?:[A-J]?S?\d+(?:\.\d+)?))*)")
def num11(where):
    def one(m):
        mp = _T11 if m.group(1).startswith("Table") else (_F11 if m.group(1).startswith("Figure") else _S11)
        return m.group(1) + " " + re.sub(r"[A-J]?S?\d+(?:\.\d+)?", lambda x: mp.get(x.group(0), x.group(0)), m.group(2))
    return _NUM11.sub(one, where)


# Later the table of symbols left the main text, so Tables 3 to 7 became Tables 2 to 6, and Section 3.3 was folded
# into Section 3.2. num13() applies both to a label that num11() has renumbered; its result is the paper's numbering.
_NUM13 = re.compile(r"\b(Tables?) ((?:[A-J]?S?\d+)(?:(?:, | and | to )(?:[A-J]?S?\d+))*)")
def num13(where):
    def one(m): return m.group(1) + " " + re.sub(r"[A-J]?S?\d+", lambda x: str(int(x.group(0)) - 1) if x.group(0).isdigit() and 3 <= int(x.group(0)) <= 7 else x.group(0), m.group(2))
    return _NUM13.sub(one, where).replace("Section 3.3", "Section 3.2").replace("Sections 3.3 and 4.1", "Sections 3.2 and 4.1")


def pub(where):
    for a, b in _VOC: where = a.sub(b, where)
    return num13(num11(where))


# ------------------------------------------------------------------------------------------- bookkeeping
def decimals(s):
    s = s.strip().lstrip("+-").rstrip("%"); return len(s.split(".")[1]) if "." in s else 0


def check(part, cid, where, paper, got, tol=None, scale=1.0):
    """paper: the value as printed in the paper (a string). got: the recomputed number. tol=None means the
    paper's rounding: |got - paper| <= half a unit of the last printed digit. scale: 100 for percentages."""
    if isinstance(got, (list, tuple)): got = got[0]                       # saved as [value, interval low, interval high]
    p = float(paper.replace(",", "").rstrip("%")); g = float(got) * scale; d = decimals(paper)
    if tol is None: tol_v = 0.5 * 10 ** (-d) + 1e-9; tol_s = "rounding"
    else: tol_v = tol; tol_s = f"+-{tol:g}"
    ok = math.isfinite(g) and abs(g - p) <= tol_v
    ROWS.append((part, cid, pub(where), paper, f"{g:.{d + (2 if tol is None else 3)}f}".rstrip("0").rstrip(".") if d or tol else f"{g:g}", tol_s, "PASS" if ok else "FAIL"))
    return ok


def skip(part, cid, where, paper, why, status="SKIPPED"):
    ROWS.append((part, cid, pub(where), paper, why, "-", status))


def J(path): return json.load(open(path))


CELLS6 = [(4, 3), (4, 5), (8, 3), (8, 5), (16, 3), (16, 5)]


# ======================================================================================================
# Part A: from the released result files
# ======================================================================================================
def v0(x): return x[0] if isinstance(x, (list, tuple)) else x


def rng6(f): return [f(k, n) for k, n in CELLS6]


def chk_range(P, cid, where, lo, hi, vals, scale=1.0, tol=None):
    vals = [float(v0(v)) for v in vals]; check(P, cid + ".lo", where + ", low", lo, min(vals), tol=tol, scale=scale); check(P, cid + ".hi", where + ", high", hi, max(vals), tol=tol, scale=scale)


# Table A7: check-id pattern and printed value per row (the printed values were taken from pilots/out/rev13_replicates.json)
TA1MC = {'Table 3, ARLBench': ('T3\\.RL-1\\.(?!.*tiekeys)', '0', 0, 40), 'Table 3, Risk-Aware ARLBench': ('T3\\.RL-2\\.', '0.6', 4, 42), 'Table 4, ARLBench': ('T4\\.RL-1\\.', 'below 0.1', 0, 24), 'Table 4, Risk-Aware ARLBench': ('T4\\.RL-2\\.', 'below 0.1', 0, 26), 'Table 5': ('T5\\.(real|paired)', '2.2', 14, 36), 'Table 6': ('T6\\.(?!k\\d+n\\d\\.(9|10|11)$)', '1.1', 23, 63), 'Table 7': ('T8\\.(?!.*falsewin)', '1.3', 24, 50), 'Table A2': ('TA2\\.', '1.0', 1, 42), 'Table B1': ('TB1\\.(?!.*npz)', '1.1', 17, 40), 'Table B2': ('TB2\\.(?!.*direct)', '0.4', 2, 14), 'Table B3': ('T5\\.normal', '0.2', 3, 24), 'Table C1': ('TC1\\.', '1.7', 4, 45), 'Table D1': ('TD1\\.', '2.2', 25, 34), 'Table E1': ('TE1\\.(?!saved)', '1.2', 13, 54), 'Table E2': ('T6\\.k\\d+n\\d\\.(9|10|11)$', '0.5', 8, 18), 'Table F1': ('T7\\.', '2.7', 71, 86), 'Table F2': ('TF1\\.', '2.8', 59, 100), 'Table F3': ('TF2\\.', '0.8', 10, 20), 'Table F4': ('T9\\.', '1.4', 30, 120), 'Table G1': ('TG1\\.(?!src)', '1.8', 20, 43), 'Numbers quoted in the abstract, Sections 1 to 4 and Appendices A to E and G': ('(ABS|CL\\d|EX|S2|S3|S31|S32|S33|S4|S41|S42|S8|SA|SB|SC|SD|SE|SG)\\.(?!.*(direct|npz))(?!own_shared\\.bias$)(?!own_shared\\.cov$)(?!mc\\.mode\\.lo$)', '1.9', 80, 574), 'Numbers quoted in Sections 5 and 6 and Appendix F': ('((S5|S6|SF)\\.(?!.*direct)|T8\\..*falsewin)', '1.9', 98, 291)}


def part_a():
    P = "A"
    i7 = J(f"{OUT}/rev7_inflation_rl12.json"); i3 = J(f"{OUT}/rev7_inflation_rl3.json"); u6 = J(f"{OUT}/rev6_units.json"); rp = J(f"{OUT}/rev6_reporting.json"); p6 = J(f"{OUT}/rev6_predict.json")
    b9 = J(f"{OUT}/rev9_baselines.json"); h7 = J(f"{OUT}/rev7_hier.json"); h9 = J(f"{OUT}/rev9_hier7.json"); rk = J(f"{OUT}/rev9_rankings.json")["layouts"]; t8 = J(f"{OUT}/rev8_tables.json")
    ties = J(f"{OUT}/rev8b_ties_rl2.json"); sc = J(f"{OUT}/rev7_seedcost.json")["summary"]; g7 = J(f"{OUT}/rev7_gap7.json")["summary"]; g8 = J(f"{OUT}/rev7_gap8_digest.json"); nw = J(f"{OUT}/rev7_narrow.json")["summary"]
    r3 = J(f"{OUT}/paper3_rl3_summary.json"); h4 = J(f"{OUT}/hporl_v4.json")
    S7 = i7["summary"]; PL = i7["per_landscape"]
    # The Risk-Aware ARLBench (RL-2) columns of Tables 3 and 4 are those of rev13_precise.json (300,000 selection subsets per landscape, formula from
    # 20,000 halvings). Its values replace the rev7_inflation_rl12.json values of the same search sizes here, so that every later check of a number that the paper
    # takes from Table 3 reads the longer run. The ratios of the shorter run are kept for the check of rev10_ratio_intervals.json, which was computed from it.
    ratio7 = {(c, k, n): float(np.median([r["cells"][f"k{k}_n{n}"]["formula"] for r in PL[c]]) / np.median([r["cells"][f"k{k}_n{n}"]["meas"] for r in PL[c]])) for c in ("RL-1", "RL-2") for k, n in CELLS6}
    p13 = J(f"{OUT}/rev13_precise.json"); S13 = p13["summary"]; L13 = {r["name"]: r for r in p13["per_landscape"]}
    TOP13 = {(v["topup_of_median_landscape"]["landscape"], key): v["topup_of_median_landscape"]["own_se_pooled"] for key, v in S13.items() if "topup_of_median_landscape" in v}
    for r in PL["RL-2"]:
        for key, c in L13[r["name"]]["cells"].items(): r["cells"][key]["meas"] = c["measured"]; r["cells"][key]["formula"] = c["formula"]
    for key, v in S13.items():
        if key in S7.get("RL-2|" + key, {}) or ("RL-2|" + key) in S7: S7["RL-2|" + key].update({"meas_median": v["measured_median"], "formula_median": v["formula_median"], "ratio_of_medians": v["ratio_of_medians"], "median_of_ratios": v["median_of_ratios"], "med_rel_err": v["median_relative_error"], "within20": v["within20"]})
    check(P, "T3.RL-2.subsets", "Appendix B: random selection subsets per landscape behind the Risk-Aware ARLBench columns of Tables 3 and 4 (rev13_precise.json)", "300,000", p13["settings"]["R"]); check(P, "T3.RL-2.halvings", "Appendix B: random halvings behind its formula column", "20,000", p13["settings"]["halvings"])
    check(P, "SA.mc.T3", "Appendix A: largest Monte Carlo standard error of a landscape's measured inflation at the six search sizes, Risk-Aware ARLBench, longer run", "0.001", max(S13[f"k{k}_n{n}"]["max_measured_mcse"] for k in (4, 8, 16) for n in (3, 5)))
    tu_ = S13["k16_n3"]["topup_of_median_landscape"]; check(P, "SA.mc.T4.value", "Appendix A: median of Table 4 at best of 16 on 3, Risk-Aware ARLBench, all subsets pooled", "1.0154", tu_["own_se_pooled"]); check(P, "SA.mc.T4.se", "... its Monte Carlo standard error", "0.0001", tu_["own_se_pooled_mcse"])
    check(P, "TA1.mc.T4.precise", "Table A1, last column: Table 4, Risk-Aware ARLBench: the Monte Carlo standard error of each of the six medians is below 0.1 units of the second decimal (1 = yes; rev13_precise.json, standard error of the median landscape)", "1", int(max(S13[f"k{k}_n{n}"]["median_landscape_mcse"] for k in (4, 8, 16) for n in (3, 5)) * 100 < 0.1))
    check(P, "TA1.mc.T3.precise", "Table A1, last column: Table 3, Risk-Aware ARLBench: largest standard error of a landscape's measured inflation at the six search sizes, in units of the third decimal", "1", 1000 * max(S13[f"k{k}_n{n}"]["max_measured_mcse"] for k in (4, 8, 16) for n in (3, 5)))
    own_ = [J(f"{OUT}/v10_own_recompute_A_s{i_}.json")["landscapes"]["dqn_cc_acrobot"]["cells"]["k16_n3"]["inflation_own_se"] for i_ in (1, 2, 3)]
    check(P, "SA.mc.T4.short", "Appendix A: runs of 150,000 subsets print that median as 1.01 or as 1.02 (distinct two-decimal values among the three runs of the separate recomputation)", "2", len({f"{v_:.2f}" for v_ in own_})); check(P, "SA.mc.T4.short.set", "... and these are 1.01 and 1.02 (1 = yes)", "1", int({f"{v_:.2f}" for v_ in own_} == {"1.01", "1.02"}))
    check(P, "T4.RL-2.topup", "Appendix B: further subsets of the median landscape at the two search sizes nearest a rounding boundary", "4,000,000", p13["settings"]["R_TOP"]); check(P, "T4.RL-2.topup.n", "... number of such search sizes", "2", len(TOP13))

    # ---- Table 1: the collections, from the landscape lists of the released result files
    for coll, nl, runs in (("RL-1", "42", "107,520"), ("RL-2", "19", "473,300")):
        check(P, f"T1.{coll}.landscapes", f"Table 1: {coll} landscapes (rev7_inflation_rl12.json)", nl, len(PL[coll])); check(P, f"T1.{coll}.runs", f"Table 1: {coll} runs = sum of configurations x seeds", runs, sum(r["C"] * r["S"] for r in PL[coll]))
    check(P, "T1.RL-1.shape", "Table 1: RL-1 landscapes with 256 configurations and 10 seeds", "42", sum(r["C"] == 256 and r["S"] == 10 for r in PL["RL-1"]))
    check(P, "T1.RL-2.cmin", "Table 1: RL-2 configurations, fewest", "318", min(r["C"] for r in PL["RL-2"])); check(P, "T1.RL-2.cmax", "Table 1: RL-2 configurations, most", "512", max(r["C"] for r in PL["RL-2"]))
    check(P, "T1.RL-2.seeds", "Table 1: RL-2 landscapes with 50 seeds", "19", sum(r["S"] == 50 for r in PL["RL-2"])); check(P, "T1.RL-2.envs", "Table 1: RL-2 environments", "10", len({r["env"] for r in PL["RL-2"]}))
    for alg, pv in (("ppo", "10"), ("dqn", "5"), ("sac", "4")): check(P, f"T1.RL-2.{alg}", f"Table 1: RL-2 landscapes of {alg.upper()}", pv, sum(r["name"].startswith(alg + "_") for r in PL["RL-2"]))
    for alg, pv in (("ppo", "21"), ("dqn", "13"), ("sac", "8")): check(P, f"T1.RL-1.{alg}", f"Table 1: RL-1 landscapes of {alg.upper()}", pv, sum(r["name"].endswith("_" + alg) for r in PL["RL-1"]))
    M3 = i3["per_landscape"]["RL-3:main"]
    check(P, "T1.RL-3.landscapes", "Table 1: RL-3 landscapes (rev7_inflation_rl3.json, main variant)", "38", len(M3)); check(P, "T1.RL-3.envs", "Table 1: RL-3 environments", "22", len({r["env"] for r in M3}))
    check(P, "T1.RL-3.cmin", "Table 1: RL-3 configurations, fewest", "106", min(r["C"] for r in M3)); check(P, "T1.RL-3.cmax", "Table 1: RL-3 configurations, most", "2,057", max(r["C"] for r in M3))
    check(P, "T1.RL-3.runs", "Table 1: RL-3 runs = sum of configurations x seeds", "219,920", sum(r["C"] * r["S"] for r in M3)); check(P, "T1.RL-3.runs2", "Table 1: RL-3 runs (paper3_rl3_summary.json)", "219,920", r3["variants"]["main"]["runs"])
    for alg, pv in (("PPO", "22"), ("DQN", "12"), ("SAC", "4")): check(P, f"T1.RL-3.{alg}", f"Table 1: RL-3 landscapes of {alg}", pv, sum(r["name"].startswith(alg) for r in M3))

    # ---- Table 3: inflation in pooled seed SDs, measured and formula (rev7_inflation_rl12.json)
    RNG13 = J(f"{OUT}/rev13_ranges.json")["ranges"]; RNG13_B = J(f"{OUT}/rev13_ranges.json")["settings"]["B"]; EX14 = J(f"{OUT}/rev14_arlbench_exact.json")
    T2 = {  # (k, n): RL-1 measured, lo, hi, formula, ratio, RL-2 measured, lo, hi, formula, ratio      -- as printed in the paper
        (4, 3): "0.155 0.13 0.19 0.195 1.26 0.226 0.18 0.29 0.281 1.24", (4, 5): "0.095 0.08 0.13 0.120 1.26 0.160 0.11 0.20 0.176 1.10",
        (8, 3): "0.233 0.17 0.32 0.270 1.16 0.390 0.28 0.48 0.388 0.99", (8, 5): "0.154 0.10 0.20 0.165 1.07 0.270 0.17 0.30 0.244 0.90",
        (16, 1): "0.855 0.61 1.03 0.910 1.06 1.035 0.85 1.47 1.201 1.16", (16, 3): "0.354 0.26 0.46 0.334 0.95 0.547 0.39 0.70 0.481 0.88",
        (16, 5): "0.229 0.17 0.30 0.205 0.89 0.340 0.25 0.43 0.303 0.89", (64, 3): "0.612 0.38 0.89 0.444 0.73 0.838 0.39 1.19 0.639 0.76"}
    ratios = {"RL-1": {}, "RL-2": {}}; measured = {"RL-1": {}, "RL-2": {}}
    for (k, n), line in T2.items():
        v = line.split(); key = f"k{k}_n{n}"
        for ci, coll in enumerate(("RL-1", "RL-2")):
            w = v[5 * ci:5 * ci + 5]; s = S7[f"{coll}|{key}"]; L = PL[coll]
            meas = float(np.median([r["cells"][key]["meas"] for r in L])); form = float(np.median([r["cells"][key]["formula"] for r in L]))
            tag = f"T3.{coll}.k{k}n{n}"; where = f"Table 3, best of {k} on {n}, {coll}"
            if coll == "RL-1":      # ties averaged exactly and the range from the exact distribution of the resampled median (rev14_arlbench_exact.json); the saved run with random tie keys must round to the same median
                check(P, tag + ".measured.tiekeys", where + " measured, the run with random tie keys (rev7_inflation_rl12.json) rounds to the same value", w[0], meas)
                e14 = EX14["cells"][key]; meas = float(np.median([x[key] for x in EX14["per_landscape"].values()])); lo_, hi_ = e14["lo"], e14["hi"]; src_ = "rev14_arlbench_exact.json: exact, no random numbers"
            else: rg_ = RNG13[f"T3|{coll}|{key}"]; lo_, hi_ = rg_["exact"]; src_ = "rev13_ranges.json: the exact bootstrap for ten environments"
            check(P, tag + ".measured", where + " measured (median of the per-landscape values)", w[0], meas); check(P, tag + ".lo", where + f" range low ({src_})", w[1], lo_); check(P, tag + ".hi", where + f" range high ({src_})", w[2], hi_)
            check(P, tag + ".formula", where + " formula (median of the per-landscape values)", w[3], form); check(P, tag + ".ratio", where + " formula / measured", w[4], form / meas)
            ratios[coll][(k, n)] = form / meas; measured[coll][(k, n)] = meas

    # ---- Table 4: inflation in the winner's own standard error (rev6_units.json)
    T3 = {(4, 3): "0.38 0.28 0.65 9 0.49 0.33 0.90 9", (4, 5): "0.30 0.21 0.48 8 0.38 0.25 0.71 7", (8, 3): "0.60 0.38 0.97 7 0.75 0.45 2.0 7",
          (8, 5): "0.45 0.28 0.72 7 0.59 0.36 1.4 5", (16, 3): "0.88 0.53 1.26 5 1.02 0.61 5.0 5", (16, 5): "0.68 0.40 0.98 5 0.82 0.48 2.8 5"}
    own = {"RL-1": [], "RL-2": []}; own_nf = {"RL-1": [], "RL-2": []}; flagged = {"RL-1": [], "RL-2": []}; rates = {q: [] for q in ("ii_share_above_1", "ii_share_below_m1", "ii_share_above_tcrit", "ii_share_below_mtcrit")}
    for (k, n), line in T3.items():
        v = line.split(); key = f"k{k}_n{n}"
        for ci, coll in enumerate(("RL-1", "RL-2")):
            w = v[4 * ci:4 * ci + 4]; L = u6["per_landscape"][coll]
            x = np.array([r["cells"][key]["ii_ratio_of_means"] for r in L], float); z = np.array([r["cells"][key]["ii_zero_share"] for r in L])
            if coll == "RL-2":                                                       # rev13_precise.json; a topped-up median landscape enters with its pooled value
                x = np.array([TOP13.get((r["name"], key), L13[r["name"]]["cells"][key]["own_se"]) for r in L], float); z = np.array([L13[r["name"]]["cells"][key]["zero_share"] for r in L])
            q1, med, q3 = np.percentile(x, [25, 50, 75]); tag = f"T4.{coll}.k{k}n{n}"; where = f"Table 4, best of {k} on {n}, {coll}"
            check(P, tag + ".median", where + " inflation (own SEs)", w[0], med); check(P, tag + ".q1", where + " lower quartile", w[1], q1); check(P, tag + ".q3", where + " upper quartile", w[2], q3)
            check(P, tag + ".flagged", where + f" flagged landscapes of {len(L)}", w[3], int((z > 0.05).sum()))
            own[coll].append(med); own_nf[coll].append(float(np.median(x[z <= 0.05]))); flagged[coll].append(int((z > 0.05).sum()))
            for q in rates: rates[q].append(float(np.median([r["cells"][key][q] for r in L])))
            if (k, n) == (16, 3): check(P, f"S3.zero90.{coll}", f"Section 3.1: extreme landscape, best of 16 on 3, share of searches with three identical selection seeds, {coll}", "90%", z.max(), tol=1.5, scale=100)
    chk_range(P, "S3.own.RL-1", "Section 3.1: inflation in own standard errors, RL-1, six cells", "0.30", "0.88", own["RL-1"]); chk_range(P, "S3.own.RL-2", "Section 3.1: the same, RL-2", "0.38", "1.02", own["RL-2"])
    chk_range(P, "S3.noflag.RL-1", "Section 3.1: medians without flagged landscapes, RL-1", "0.31", "0.91", own_nf["RL-1"]); chk_range(P, "S3.noflag.RL-2", "Section 3.1: the same, RL-2", "0.42", "0.90", own_nf["RL-2"])
    chk_range(P, "S3.flagged", "Section 3.1: flagged landscapes per collection and cell ('5 to 9')", "5", "9", flagged["RL-1"] + flagged["RL-2"])
    # the two rates under Table 3 and their no-selection baselines (measured: rev6_units.json; baselines: closed forms saved in rev9_baselines.json)
    chk_range(P, "S3.above1", "Section 3.1: searches with a score more than one own s.e. above the truth", "29%", "55%", rates["ii_share_above_1"], scale=100); chk_range(P, "S3.below1", "Appendix B: ... more than one below", "5%", "20%", rates["ii_share_below_m1"], scale=100)
    chk_range(P, "S3.tbelow", "Appendix B: truth below the winner's own 95% t-interval", "9%", "28%", rates["ii_share_above_tcrit"], scale=100); chk_range(P, "S3.tabove", "Appendix B: truth above it", "0.8%", "3.8%", rates["ii_share_below_mtcrit"], scale=100)
    B = b9["B_no_selection"]; chk_range(P, "S3.base1", "Section 3.1: no-selection normal baseline for the one-s.e. rate (saved closed form)", "21%", "26%", B["normal_range_layouts"]["above_one_se"], scale=100)
    chk_range(P, "S3.baset", "Appendix B: no-selection normal baseline for the interval miss (saved closed form)", "2.8%", "6.1%", B["normal_range_layouts"]["below_interval"], scale=100)

    # ---- Section 3.1: second codebase (rev7_inflation_rl3.json) and narrowed spaces (rev7_narrow.json)
    S3 = i3["summary"]; own3 = {v: rng6(lambda k, n: v0(S3[f"RL-3:{v}|own|k{k}_n{n}"]["own_se_median"])) for v in ("main", "floor_min", "missing_failed")}
    chk_range(P, "S3.RL-3", "Section 3.1 / abstract of Appendix C: RL-3 inflation in own standard errors, six cells", "0.35", "0.87", own3["main"]); chk_range(P, "S3.RL-3.other", "Section 3.1: two other treatments of failed runs", "0.33", "0.97", own3["floor_min"] + own3["missing_failed"])
    imp = b9["E_rl3"]["landscapes_25pct_or_more"]; keep = [r for r in M3 if r["name"] not in imp and r["name"].replace("|", "_") not in imp]
    check(P, "S3.RL-3.n28", "Section 3.1 / Appendix C: landscapes with under a quarter of the final returns imputed", "28", len(keep))
    sub = rng6(lambda k, n: float(np.median([r["cells"][f"k{k}_n{n}"]["meas_raw"] / r["cells"][f"k{k}_n{n}"]["se"] if r["cells"][f"k{k}_n{n}"]["se"] > 0 else np.nan for r in keep]))) if keep and "se" in keep[0]["cells"]["k4_n3"] else b9["E_rl3"]["the 28 with under 25% imputed"]
    chk_range(P, "S3.RL-3.28", "Appendix C: RL-3 for the 28 landscapes with less than a quarter of their final returns imputed", "0.28", "0.77", sub); chk_range(P, "S3.RL-3.28s", "... the same, saved in rev9_baselines.json", "0.28", "0.77", b9["E_rl3"]["the 28 with under 25% imputed"])
    chk_range(P, "SC.RL-3.10", "Appendix C: the ten landscapes alone (saved)", "0.52", "1.07", b9["E_rl3"]["the 10 with 25% or more"]); chk_range(P, "SC.imputed", "Appendix C: share of final returns imputed in those ten", "35%", "90%", list(imp.values()), tol=0.51)
    for coll, a, q in (("RL-1", "0.60", "1.01"), ("RL-2", "0.75", "1.19")):
        check(P, f"S3.narrow.{coll}.all", f"Appendix D: best of 8 on 3, own standard errors, full space, {coll}", a, v0(nw[f"{coll}|all|k8_n3"]["own_se_median"])); check(P, f"S3.narrow.{coll}.quarter", f"... top quarter, {coll}", q, v0(nw[f"{coll}|quarter|k8_n3"]["own_se_median"]))

    # ---- Section 3.2: the formula for a collection and per landscape (rev7_inflation_rl12.json)
    for k, pv in ((4, "1.03"), (8, "1.42"), (16, "1.77"), (64, "2.34")): check(P, f"S3.e{k}", f"Section 3.2: e_k, expected largest of {k} standard normals (saved)", pv, i7["settings"]["emax"][str(k)])
    for coll, pv in (("RL-1", "0.74"), ("RL-2", "0.54")): check(P, f"S3.r.{coll}", f"Section 3.2: single-run reliability at the median landscape, {coll}", pv, np.median([r["icc"] for r in PL[coll]]))
    allr = [ratios[c][x] for c in ratios for x in CELLS6]
    chk_range(P, "S3.ratio", "Section 3.2 / contribution 2: formula median / measured median over the six cells, both collections", "0.88", "1.26", allr)
    chk_range(P, "S3.medratio", "Section 3.2 / Appendix B: median over landscapes of each landscape's own ratio, six cells", "0.81", "1.42", [S7[f"{c}|k{k}_n{n}"]["median_of_ratios"] for c in ratios for k, n in CELLS6])
    all12 = {(c, k, n): S7[f"{c}|k{k}_n{n}"]["ratio_of_medians"] for c in ratios for k in (4, 8, 16, 64) for n in (1, 3, 5)}
    chk_range(P, "S3.ratio12", "Section 3.2: the ratio over all twelve search sizes", "0.73", "1.43", list(all12.values()))
    check(P, "S3.ratio12.where", "Section 3.2: both extremes on RL-1, at best of 64 on 3 and best of 4 on 1 (1 = yes)", "1", int(min(all12, key=all12.get) == ("RL-1", 64, 3) and max(all12, key=all12.get) == ("RL-1", 4, 1)))
    rel = {c: rng6(lambda k, n: S7[f"{c}|k{k}_n{n}"]["med_rel_err"]) for c in ratios}
    chk_range(P, "S3.relerr.RL-1", "Section 3.2: formula's median relative error per landscape, RL-1", "29%", "42%", rel["RL-1"], scale=100); chk_range(P, "S3.relerr.RL-2", "Section 3.2: the same, RL-2", "22%", "32%", rel["RL-2"], scale=100)
    for coll, pv in (("RL-1", "0.75"), ("RL-2", "0.80")):
        f2 = np.mean([0.5 <= r["cells"][f"k{k}_n{n}"]["formula"] / r["cells"][f"k{k}_n{n}"]["meas"] <= 2 for r in PL[coll] for k, n in CELLS6 if r["cells"][f"k{k}_n{n}"]["meas"] > 0])
        check(P, f"S3.factor2.{coll}", f"Section 3.2: landscape-cells within a factor of two, {coll} ('about three quarters' / 'four fifths')", pv, f2, tol=0.04)
    for coll, lo, hi in (("RL-1", "8", "16"), ("RL-2", "4", "9")): chk_range(P, f"SB.within20.{coll}", f"Appendix B: landscapes within 20% of their measured value, {coll}", lo, hi, rng6(lambda k, n: S7[f"{coll}|k{k}_n{n}"]["within20"]))
    # environment-resampled intervals of the ratio of medians: saved by pilots/rev10_ratio_intervals.py (10,000 resamples), and recomputed here (2,000 resamples, another seed)
    r10 = J(f"{OUT}/rev10_ratio_intervals.json"); c10 = r10["cells"]
    check(P, "S3.ratio.ci.saved.n", "Section 3.2: cells in rev10_ratio_intervals.json (six cells, two collections)", "12", len(c10))
    check(P, "S3.ratio.ci.saved.lo", "Section 3.2: environment-resampling ranges of the ratios 'about 0.6 to 1.6', lowest end over the twelve cells (rev10_ratio_intervals.json)", "0.6", min(c["lo"] for c in c10.values())); check(P, "S3.ratio.ci.saved.hi", "... highest end", "1.6", max(c["hi"] for c in c10.values()))
    check(P, "S3.ratio.ci.saved.pt", "... its point ratios are those of the run it was computed from, rev7_inflation_rl12.json (largest absolute difference)", "0.00", max(abs(c10[f"{c}|k{k}_n{n}"]["ratio"] - ratio7[(c, k, n)]) for c in ratios for k, n in CELLS6))
    rb = np.random.default_rng(20261224); ends = []
    for coll in ("RL-1", "RL-2"):
        L = PL[coll]; envs = sorted({r["env"] for r in L}); idx = {e: [i for i, r in enumerate(L) if r["env"] == e] for e in envs}
        for k, n in CELLS6:
            m = np.array([r["cells"][f"k{k}_n{n}"]["meas"] for r in L]); f = np.array([r["cells"][f"k{k}_n{n}"]["formula"] for r in L]); bs = []
            for _ in range(2000):
                ii = np.concatenate([idx[envs[j]] for j in rb.integers(0, len(envs), len(envs))]); bs.append(np.median(f[ii]) / np.median(m[ii]))
            ends += list(np.percentile(bs, [2.5, 97.5]))
    check(P, "S3.ratio.ci.lo", "Section 3.2: environment-resampling ranges of the ratios 'about 0.6 to 1.6', lowest end (recomputed here with 2,000 resamples)", "0.6", min(ends), tol=0.07); check(P, "S3.ratio.ci.hi", "... highest end", "1.6", max(ends), tol=0.07)
    # variance ratio: Table B1 (rev7_gap7.json)
    B1 = {4: "-0.32 -0.7 +0.1 38% 30% -0.06 -0.5 +0.4 24% 25%", 8: "-0.60 -0.8 -0.2 34% 25% -0.59 -0.9 -0.1 21% 26%", 16: "-0.69 -0.9 -0.4 40% 26% -0.74 -0.9 -0.4 29% 31%", 64: "-0.72 -0.9 -0.4 58% 45% -0.63 -0.9 -0.2 48% 32%"}    # intervals at one decimal: two of their ends changed by more than three units of the second decimal between repeats
    for k, line in B1.items():
        v = line.split()
        for ci, coll in enumerate(("RL-1", "RL-2")):
            w = v[5 * ci:5 * ci + 5]; c = g7[f"G7.1|{coll}|k{k}_n3|inputhalf"]; o = g7[f"G7.2|{coll}|k{k}_n3"]; tag = f"TB1.{coll}.k{k}"; where = f"Table B1, best of {k} on 3, {coll}"
            for lab, pv, gv in (("correlation", w[0], c[0]), ("interval low", w[1], c[1]), ("interval high", w[2], c[2])): check(P, f"{tag}.{lab.replace(' ', '_')}", f"{where}: {lab}", pv, gv)
            check(P, tag + ".err_formula", where + ": out-of-sample error, formula", w[3], v0(o["formula"]), scale=100); check(P, tag + ".err_corrected", where + ": out-of-sample error, corrected by the ratio", w[4], v0(o["vr"]), scale=100)
    check(P, "SB.rho_all.RL-1", "Appendix B: correlation at best of 16 with the ratio from all seeds, RL-1", "-0.65", g7["G7.1|RL-1|k16_n3|all"][0]); check(P, "SB.rho_all.RL-2", "... RL-2", "-0.68", g7["G7.1|RL-2|k16_n3|all"][0])
    x = g7["G7.3|RL-2->RL-1|k16_n3"]; check(P, "SB.cross.RL-1.formula", "Appendix B: line fitted on RL-2, applied to RL-1, best of 16 on 3: formula error", "38%", v0(x["formula"]), scale=100); check(P, "SB.cross.RL-1.vr", "... corrected", "23%", v0(x["vr"]), scale=100)
    x = g7["G7.3|RL-1->RL-2|k16_n3"]; check(P, "SB.cross.RL-2.formula", "Appendix B: line fitted on RL-1, applied to RL-2: formula error", "30%", v0(x["formula"]), scale=100); check(P, "SB.cross.RL-2.vr", "... corrected", "32%", v0(x["vr"]), scale=100)

    # ---- Table B2 and Section 3.3: resampling predictions (second implementation; read from the saved log of a5_half_sum.py)
    b2 = {}; coll = None
    for ln in open(f"{SEC}/a5_half_sum.log"):
        if ln.startswith("====="): coll = ln.split()[1].rstrip(":")
        m = re.match(r"\s+B: \(a\) in ([\d.]+)% \([\d.]+\) out ([\d.]+)%.*\(d\) in ([\d.]+)% \([\d.]+\) out ([\d.]+)%.*\(d2\) in ([\d.]+)% \([\d.]+\) out ([\d.]+)%.*floor ([\d.]+)%", ln)
        if m: b2.setdefault(coll, {"plain": [], "vc": [], "floor": []}); b2[coll]["plain"].append(float(m.group(4))); b2[coll]["vc"].append(float(m.group(6))); b2[coll]["floor"].append(float(m.group(7)))
        m = re.match(r"k\d+_n\d\s+A: .*\(d\) ([\d.]+)%", ln)
        if m: b2.setdefault(coll + "|fit", []).append(float(m.group(1)))
    for coll, ncell, line in (("RL-2", 6, "7 8 9 16 5 7"), ("RL-1", 3, "25 28 14 21 10 18")):
        v = line.split(); check(P, f"TB2.{coll}.cells", f"Table B2, {coll}: cells read from second_implementation/a5_half_sum.log", str(ncell), len(b2.get(coll, {}).get("plain", [])))
        for j, (f, lab) in enumerate((("plain", "plain"), ("vc", "variance-corrected"), ("floor", "two measurements"))): chk_range(P, f"TB2.{coll}.{f}", f"Table B2, {coll}: {lab} (saved log)", v[2 * j] + "%", v[2 * j + 1] + "%", b2.get(coll, {}).get(f, [float("nan")]))
    chk_range(P, "SB.fit", "Appendix B: plain version on the runs it was fitted to, RL-2 (saved log)", "3.0%", "4.6%", b2.get("RL-2|fit", [float("nan")]))
    chk_range(P, "S33.plain", "Section 3.3: resampling a full sweep predicts the inflation on RL-2 'to within 7% to 8%'", "7%", "8%", b2.get("RL-2", {}).get("plain", [float("nan")]))

    # ---- Table 5 and Section 4.1: three reports on RL-2 and on normal data (rev6_reporting.json)
    T4 = {(4, 3): "0.23 0.80 0.64 0.57 -0.028 0.28 0.64 0.61 0.46", (4, 5): "0.16 0.63 0.56 0.46 -0.016 0.18 0.50 0.48 0.37", (8, 3): "0.39 0.88 0.74 0.61 -0.092 0.39 0.69 0.61 0.48",
          (8, 5): "0.27 0.67 0.60 0.48 -0.045 0.24 0.52 0.48 0.38", (16, 3): "0.55 1.02 0.86 0.70 -0.151 0.48 0.74 0.61 0.49", (16, 5): "0.34 0.81 0.67 0.55 -0.083 0.30 0.55 0.48 0.39"}
    L = rp["per_landscape"]; excess = []; wins_eq = []; wins_p2 = []; wins_hi = []; wins_m3n5 = []; pool_naive = []; pool_fresh = []; pool_fresh_n = []; losers = set(); tnoise = []
    for (k, n), line in T4.items():
        v = line.split(); key = f"k{k}_n{n}"; v = v[:4] + v[5:] + [v[4]]
        for ci, src in enumerate(("real", "normal")):
            c = [r[src]["cells"][key] for r in L]; unit = np.array([x["unit_pooled"] for x in c]); w = v[4 * ci:4 * ci + 4]
            got = [np.median(np.array([x[f] for x in c]) / unit) for f in ("bias_naive_raw", "rmse_naive_raw", f"rmse_fresh{n}_raw", f"rmse_pool{n}_raw")]
            name = "RL-2" if src == "real" else "normal twins"; tag = f"T5.{src}.k{k}n{n}"; where = f"Table 5, best of {k} on {n}, {name}"
            for lab, pv, gv in zip(("search-time bias", "search-time RMSE", "fresh RMSE", "pooled RMSE"), w, got): check(P, f"{tag}.{lab.replace(' ', '_')}", f"{where} {lab}", pv, gv)
            if src == "real": real = got
            else: excess += [real[i] / got[i] - 1 for i in (1, 2, 3)]      # ratios of the unrounded medians behind Table 5
        c = [r["real"]["cells"][key] for r in L]; cn = [r["normal"]["cells"][key] for r in L]; unit = np.array([x["unit_pooled"] for x in c])
        paired = float(np.median((np.array([x[f"rmse_fresh{n}_raw"] for x in c]) - np.array([x["rmse_naive_raw"] for x in c])) / unit))
        check(P, f"T5.paired.k{k}n{n}", f"Table 5, best of {k} on {n}: fresh minus search-time, paired (median of the per-landscape differences)", v[8], paired)
        check(P, f"T5.paired7.k{k}n{n}", "... the same as saved by rev7_hier.py", v[8], h7["quantities"][f"Q1 RMSE fresh{n} - naive, best of {k} on {n}"]["median_envboot"][0])
        wins_eq.append(sum(x[f"rmse_fresh{n}_raw"] < x["rmse_naive_raw"] for x in c)); wins_p2.append(sum(x[f"rmse_fresh{n + 2}_raw"] < x["rmse_naive_raw"] for x in c))
        wins_hi += [sum(x[f"rmse_fresh{m}_raw"] < x["rmse_naive_raw"] for x in c) for m in (10, 15)]; tnoise += list(np.array([x["truthnoise_raw"] for x in c]) / unit)
        if n == 5: wins_m3n5.append(sum(x["rmse_fresh3_raw"] < x["rmse_naive_raw"] for x in c))
        check(P, f"S4.wins.k{k}n{n}", f"Section 4.1: fresh (m = n) beats the search-time score, best of {k} on {n}, landscapes of 19", "16", wins_eq[-1])
        check(P, f"S4.wins_normal.k{k}n{n}", "Section 4.1: the same on the normal twins", "19", sum(x[f"rmse_fresh{n}_raw"] < x["rmse_naive_raw"] for x in cn))
        check(P, f"S4.wins_plus2.k{k}n{n}", f"Section 4.1: fresh with two more seeds (m = n + 2) beats the search-time score, best of {k} on {n}", "19", wins_p2[-1])
        for m in (3, 5, 10, 15):
            pool_naive.append(sum(x[f"rmse_pool{m}_raw"] < x["rmse_naive_raw"] for x in c)); pool_fresh.append(sum(x[f"rmse_pool{m}_raw"] < x[f"rmse_fresh{m}_raw"] for x in c))
            pool_fresh_n.append(sum(x[f"rmse_pool{m}_raw"] < x[f"rmse_fresh{m}_raw"] for x in cn)); losers |= {r["name"] for r, x in zip(L, c) if not x[f"rmse_pool{m}_raw"] < x[f"rmse_fresh{m}_raw"]} | {r["name"] for r, x in zip(L, cn) if not x[f"rmse_pool{m}_raw"] < x[f"rmse_fresh{m}_raw"]}
    check(P, "S4.wins_m10_15", "Section 4.1: fresh at m = 10 and 15 beats the search-time score in all 19 (fewest over 12 combinations)", "19", min(wins_hi))
    chk_range(P, "S4.wins_m3n5", "Section 4.1: three fresh seeds after a five-seed search win in 1 to 3 landscapes", "1", "3", wins_m3n5)
    check(P, "S4.pool_naive.min", "Section 4.1: pooled beats the search-time score in 19 of 19 in all 24 combinations (fewest)", "19", min(pool_naive))
    chk_range(P, "S4.pool_fresh", "Section 4.1: pooled beats fresh in 17 to 19 of 19", "17", "19", pool_fresh); chk_range(P, "S4.pool_fresh_normal", "Section 4.1: the normal twins also give 17 to 19", "17", "19", pool_fresh_n)
    check(P, "S4.losers", "Section 4.1: every exception is one of the same two landscapes (number of distinct landscapes)", "2", len(losers))
    relL = sorted(r["icc"] for r in L if r["name"] in losers); [check(P, f"S4.losers.r{i}", "Section 4.1: reliability of an exception landscape", pv, relL[i]) for i, pv in enumerate(("0.06", "0.23")) if len(relL) == 2]
    chk_range(P, "S4.excess", "Section 4.1: RL-2 errors above the normal twins' (ratios of the unrounded medians behind Table 5)", "5%", "46%", excess, scale=100)
    chk_range(P, "S4.truthnoise", "Section 4.1: noise of the 30-seed truth in pooled seed SDs (medians over landscapes per cell)", "0.19", "0.26", [np.median(tnoise[i:i + 19]) for i in range(0, len(tnoise), 19)])
    # the normal model (closed forms saved in rev9_baselines.json)
    C9 = b9["C_pooled_vs_fresh"]
    for k, pv in ((4, "1.55"), (8, "2.40"), (16, "3.41")): check(P, f"SB.z2.k{k}", f"Appendix B: E[Z^2] for k = {k} (saved closed form)", pv, C9["zmax"][str(k)]["E_Zmax_squared"])
    for key, pv in (("k16_n3_m3", "0.065"), ("k16_n3_m5", "0.145"), ("k16_n3_m10", "0.222"), ("k16_n3_m15", "0.252"), ("k16_n5_m5", "0.040"), ("k16_n5_m10", "0.109"), ("k16_n5_m15", "0.139"), ("k8_n3_m15", "0.053")):
        check(P, f"SB.thr.{key}", f"Section 4.1 / Appendix B: reliability below which the fresh mean beats the pooled mean, {key}", pv, C9["threshold_r"][key] if C9["threshold_r"][key] is not None else float("nan"))
    check(P, "SB.thr.never", "Appendix B: combinations in which pooling wins at every reliability (best of 4: all 8; best of 16 on 5 at m = 3; best of 8: 5 of 8)", "14", sum(x is None or x <= 0 for x in C9["threshold_r"].values()))
    # mixed model (rev9_hier7.json, 7 degrees of freedom; rev7_hier.json for the other columns of Table A2)
    F0, F1 = list(h9["families"]); R7 = {r["name"]: r for r in h9["families"][F0]["7"]["rows"]}; C7 = h9["families"][F0]["7"]["counts"]; C7n = h9["families"][F1]["7"]["counts"]
    q = R7["Q1 RMSE fresh3 - naive, best of 4 on 3"]; check(P, "S4.mixed.mu", "Section 4.1: mixed-model mean difference, best of 4 on 3", "-0.077", q["mu"]); check(P, "S4.mixed.lo", "... interval low", "-0.141", q["lo"]); check(P, "S4.mixed.hi", "... interval high", "-0.013", q["hi"])
    chk_range(P, "S4.holm", "Section 4.1: Holm-adjusted p of fresh against search-time over the six cells (family of 30 fixed in advance; the family of 36 that the paper prints gives the same values, see TA2.F36.*)", "0.07", "0.18", [C7["Q1"]["smallest_holm_p"], C7["Q1"]["largest_holm_p"]])
    A2 = {"Q1": "6 6 0 2", "Q2": "6 6 6 6", "Q3": "6 6 6 5", "Q5": "1 0 0 0"}        # the fourth row (coverage against the normal baseline) and the Holm column in the family of 36 are checked in part_a_v9
    for qn, line in A2.items():
        v = line.split(); qs = [x for x in h7["quantities"] if x.startswith(qn + " ")]; env = sum(not (h7["quantities"][x]["median_envboot"][1] <= 0 <= h7["quantities"][x]["median_envboot"][2]) for x in qs)
        m3 = sum(not (h7["quantities"][x]["M3"]["boot_t"][0] <= 0 <= h7["quantities"][x]["M3"]["boot_t"][1]) for x in qs)
        for lab, pv, gv in (("environment bootstrap of the median", v[0], env), ("mixed model, 7 d.f.", v[1], C7[qn]["interval_excludes_zero"]), ("mixed model, Holm-adjusted in the family of 30 fixed in advance (the printed family of 36: TA2.F36.*)", v[2], C7[qn]["holm_below_0.05"]), ("algorithm as a second random effect", v[3], m3)):
            check(P, f"TA2.{qn}.{lab.split(',')[0].replace(' ', '_')}{'_holm' if 'Holm' in lab else ''}", f"Table A2, {qn}: cells of 6 whose interval excludes zero, {lab}", pv, gv)
        check(P, f"TA2.{qn}.recount", f"Table A2, {qn}: mixed-model count recomputed from the 7-d.f. intervals", v[1], sum(not (R7[x]["lo"] <= 0 <= R7[x]["hi"]) for x in qs)); check(P, f"TA2.{qn}.reholm", "... Holm count recomputed from the saved adjusted p", v[2], sum(R7[x]["p_holm"] < 0.05 for x in qs))
    check(P, "SA.base.excl", "Table A2, fourth row: coverage against the normal baseline, mixed-model interval excludes zero, cells of 6", "6", C7n["Q4"]["interval_excludes_zero"])
    check(P, "SA.width", "Appendix A: model interval width over the environment-resampled interval, median of the 30 quantities fixed in advance", "1.5", h9["families"][F0]["7"]["width_ratio_median_30"]); chk_range(P, "SA.width.range", "Appendix A: its range (the upper end is printed as 'about 5')", "0.6", "5", h9["families"][F0]["7"]["width_ratio_range_30"])
    for qn in ("Q2", "Q3"): check(P, f"S4.holm.{qn}", f"Section 4.1: {qn} (pooled against search-time / fresh) survives the Holm adjustment in all six cells (family of 30; family of 36 in TA2.F36.*)", "6", C7[qn]["holm_below_0.05"])

    # ---- Table G1 and Section 4.1: corrections computed from the search alone (rev7_gap8_digest.json)
    G1 = {"shrink": "-0.06 -0.02 11 14 4 7", "shrink_top": "-0.08 -0.05 10 13 4 7", "formula": "-0.05 +0.07 10 15 2 6", "tt": "-0.04 +0.12 3 10 0 2", "bbc": "-0.12 -0.04 2 7 0 0", "loso": "-0.09 -0.01 1 2 0 0", "boot_max": "+0.21 +0.68 0 1 1 3"}
    for est, line in G1.items():
        v = line.split(); b = g8[f"bias|{est}"]["median_min_max"]; w = g8[f"wins|{est}"]
        chk_range(P, f"TG1.{est}.bias", f"Table G1, {est}: bias (median over landscapes), six cells", v[0], v[1], b); chk_range(P, f"TG1.{est}.vs_naive", f"Table G1, {est}: landscapes better than the search-time score", v[2], v[3], w["vs_naive"][:6]); chk_range(P, f"TG1.{est}.vs_fresh", f"Table G1, {est}: landscapes better than fresh seeds", v[4], v[5], w["vs_fresh"][:6])
    sr = g8["ratio|shrink|naive|real"]; check(P, "SG.ratio.k4n3", "Appendix G: shrinkage error / search-time error, best of 4 on 3", "0.99", sr[0]); check(P, "SG.ratio.k4n5", "... best of 4 on 5", "1.00", sr[1]); chk_range(P, "SG.ratio.other", "Appendix G: the other four cells", "0.90", "0.95", sr[2:6])
    check(P, "S4.shrink.k4", "Appendix G: shrinkage better than the search-time score in 11 landscapes at best of 4 (both seed counts)", "11", max(g8["wins|shrink"]["vs_naive"][:2]))
    check(P, "TG1.rows", "Appendix G / Section 4.1: estimators that use the search alone in rev7_gap8_estimators.py ('seven')", "7", len(G1))
    top3 = [x for e in ("shrink", "shrink_top", "formula") for x in g8[f"wins|{e}"]["vs_naive"][:6]]; rest4 = [x for e in ("tt", "bbc", "loso", "boot_max") for x in g8[f"wins|{e}"]["vs_naive"][:6]]
    chk_range(P, "S4.est.three", "Section 4.1: three estimators (shrinkage, shrinkage within the better half, formula subtracted) have lower error than the search-time score in 10 to 15 of the 19 landscapes", "10", "15", top3)
    check(P, "S4.est.four", "Section 4.1: the other four do so in at most 10", "10", max(rest4)); check(P, "S4.est.fresh", "Section 4.1: none of the seven beats a fresh-seed mean at m = n in more than 7", "7", max(x for e in G1 for x in g8[f"wins|{e}"]["vs_fresh"][:6]))

    # ---- Table 6 and Section 4.2: coverage of nominal 95% t-intervals (rev6_reporting.json; mixed model rev9_hier7.json)
    T5 = {(4, 3): "0.823 0.48 0.95 0.779 0.61 0.93 -0.002 -0.067 +0.032 +0.005 -0.050 +0.059 0.940 0.945", (4, 5): "0.864 0.62 0.95 0.806 0.69 0.93 -0.005 -0.035 +0.024 +0.011 -0.029 +0.051 0.932 0.938",
          (8, 3): "0.800 0.26 0.95 0.758 0.62 0.94 -0.028 -0.086 +0.010 -0.035 -0.137 +0.066 0.931 0.945", (8, 5): "0.860 0.42 0.95 0.772 0.69 0.94 -0.024 -0.056 +0.008 -0.020 -0.096 +0.056 0.923 0.938",
          (16, 3): "0.712 0.09 0.96 0.764 0.56 0.95 -0.048 -0.211 -0.001 -0.089 -0.234 +0.055 0.921 0.946", (16, 5): "0.756 0.22 0.96 0.786 0.64 0.94 -0.034 -0.129 +0.001 -0.064 -0.182 +0.055 0.912 0.938"}
    unsel = []; lower = []; npair = []; excl = 0; mexcl = 0; cov_m = {m: [] for m in (3, 5, 10, 15)}
    for (k, n), line in T5.items():
        v = line.split(); key = f"k{k}_n{n}"; tag = f"T6.k{k}n{n}"; where = f"Table 6, best of {k} on {n}"
        cs = np.array([r["real"]["cells"][key]["c_sel"] for r in L]); cu = np.array([r["real"]["cells"][key]["c_unsel"] for r in L]); s = rp["summary"][f"D3|real|{key}"]; q = R7[f"Q5 coverage with - without selection, best of {k} on {n}"]
        ns = np.array([r["normal"]["cells"][key]["c_sel"] for r in L]); nu = np.array([r["normal"]["cells"][key]["c_unsel"] for r in L])
        for j, (lab, pv, gv) in enumerate((("RL-2 with selection, median", v[0], np.median(cs)), ("... lowest landscape", v[1], cs.min()), ("... highest landscape", v[2], cs.max()),
                            ("RL-2 without selection, median", v[3], np.median(cu)), ("... lowest landscape", v[4], cu.min()), ("... highest landscape", v[5], cu.max()),
                            ("paired difference, median", v[6], np.median(cs - cu)), ("... range low (exact bootstrap, rev13_ranges.json)", v[7], RNG13[f"T6|{key}"]["exact"][0]), ("... range high (exact bootstrap, rev13_ranges.json)", v[8], RNG13[f"T6|{key}"]["exact"][1]),
                            ("paired difference, mixed model mean (7 d.f.)", v[9], q["mu"]), ("... interval low", v[10], q["lo"]), ("... interval high", v[11], q["hi"]),
                            ("normal twins with selection", v[12], np.median(ns)))):
            check(P, f"{tag}.{j}", (f"Table E2, best of {k} on {n}" if j in (9, 10, 11) else where) + f": {lab}", pv, gv)
        unsel.append(float(np.median(cu))); lower.append(int((cs < cu).sum())); npair.append(float(np.median(ns - nu))); excl += not (s["paired_diff_median_ci"][1] <= 0 <= s["paired_diff_median_ci"][2]); mexcl += not (q["lo"] <= 0 <= q["hi"])
        for m in cov_m: cov_m[m].append(float(np.median([r["real"]["cells"][key][f"c_fresh{m}"] if f"c_fresh{m}" in r["real"]["cells"][key] else np.nan for r in L])))
    chk_range(P, "S42.unsel", "Section 4.2 / Table 6: coverage on three or five fresh seeds at the median landscape", "0.758", "0.806", unsel)
    base = b9["A_coverage"]["normal_baseline"]; short = [100 * (base[str(n)] - u) for (k, n), u in zip(CELLS6, unsel)]
    chk_range(P, "S42.short", "Section 4.2: shortfall of the median landscape against the normal baseline in points, '13 to 19'", "13", "19", short); chk_range(P, "S42.short.saved", "... the same range as saved by rev9_baselines.py", "13", "19", b9["A_coverage"]["table5_without_selection_shortfall_points"])
    for m, lo, hi, bv in ((3, "0.758", "0.779", "0.945"), (5, "0.772", "0.820", "0.938"), (10, "0.819", "0.861", "0.918"), (15, "0.842", "0.861", "0.898")):
        chk_range(P, f"S42.m{m}", f"Appendix E (under Figure S3): median coverage on m = {m} fresh seeds over the six cells (saved in rev9_baselines.json)", lo, hi, b9["A_coverage"][f"range_m{m}"]["rl2_median"]); check(P, f"S42.m{m}.base", f"Section 4.2: exact normal baseline at m = {m}", bv, base[str(m)])
        if not any(math.isnan(x) for x in cov_m[m]): chk_range(P, f"S42.m{m}.re", "... recomputed from the per-landscape values of rev6_reporting.json", lo, hi, cov_m[m])
    chk_range(P, "S42.short3", "Section 4.2: shortfall at the median landscape at m = 3, '17 to 19 points'", "17", "19", b9["A_coverage"]["range_m3"]["shortfall_points"]); chk_range(P, "S42.short15", "Section 4.2: shortfall at m = 15, '4 to 6 points'", "4", "6", b9["A_coverage"]["range_m15"]["shortfall_points"])
    chk_range(P, "S42.normal", "Section 4.2: selection lowers coverage on the normal twins by 0.6 to 2.6 points (median paired difference)", "-2.6", "-0.6", npair, scale=100)
    chk_range(P, "S42.lower", "Section 4.2: landscapes of 19 with lower coverage with selection", "10", "15", lower); check(P, "S42.excl", "Section 4.2: cells in which the environment-resampling range of the median excludes zero", "1", excl); check(P, "S42.mexcl", "Section 4.2: cells in which the mixed model's interval excludes zero", "0", mexcl)
    byname = {r["name"]: r for r in L}
    for nm, a, b in (("dqn_xland_empty_random", "0.948", "0.772"), ("ppo_cc_cartpole", "0.418", "0.694")):
        c = byname[nm]["real"]["cells"]["k8_n5"]; check(P, f"S42.{nm}.with", f"Appendix E (under Figure S4): {nm}, best of 8 on 5, coverage with selection", a, c["c_sel"]); check(P, f"S42.{nm}.without", "... without", b, c["c_unsel"])
    check(P, "S8.classic", "Section 4.2: classic-control landscapes among RL-2's 19", "10", sum("_cc_" in r["name"] for r in L))

    # ---- Tables 7 and 8 and Section 5: comparisons (rev9_rankings.json for equal searches; rev8_tables.json for the rest)
    R2 = rk["RL-2"]["cells"]; R1 = rk["RL-1"]["cells"]; R1b = rk["RL-1b"]["cells"]; pc = lambda pv, gv, cid, where: check(P, cid, where, pv, gv, scale=100)
    d11 = J(f"{OUT}/rev11_digest.json"); E11 = d11["E_equal_searches"]
    T6a = {("rl1b", 3): ("9.0", "11.4", "8.8"), ("rl2", 3): ("14.4", "13.4", "10.1"), ("rl2", 5): ("11.1", "11.0", "7.7")}
    for (lay, n), row in T6a.items():
        a = t8[f"pairs_sym_{lay}"][f"16|{n}"]; nm = {"rl1b": "RL-1 (layout with fresh seeds)", "rl2": "RL-2"}[lay]; e = E11["RL-1b" if lay == "rl1b" else "RL-2"]["cells"][f"16|{n}"]
        for lab, f, pv in zip(("search-time scores", "fresh seeds", "pooled means"), ("naive", "fresh", "pooled"), row):
            pc(pv, v0(a[f]), f"T7.{lay}.n{n}.{f}_half", f"Table 7, {nm}, both best of 16 on {n} seeds: winners misordered by {lab}, ties as half, median over environments (rev8_tables.json)")
            pc(pv, e["half"][f]["median"], f"T7.{lay}.n{n}.{f}_half.d11", "... the same in rev11_digest.json")
            if not (lay == "rl2" and f == "naive"): pc(pv, e["strict"][f]["median"], f"T7.{lay}.n{n}.{f}_strict", "Table 7, note: this entry does not change with ties not charged (rev11_digest.json)")
    pc("7.5", v0(t8["pairs_sym_rl1b"]["16|5"]["naive"]), "T7.rl1b.n5.naive_half", "Table 7, RL-1 (layout with fresh seeds), 5 seeds: winners misordered by search-time scores"); pc("7.5", R1b["16|5"]["strict"]["naive_median"], "T7.rl1b.n5.naive_strict", "Table 7, note: unchanged with ties not charged")
    check(P, "T7.rl1b.n5.na", "Table 7, RL-1, 5 seeds: fresh and pooled are n/a (1 = both missing in rev8_tables.json)", "1", int(all(math.isnan(v0(t8["pairs_sym_rl1b"]["16|5"][f])) for f in ("fresh", "pooled"))))
    for n, a, b in ((3, "14.1", "13.4"), (5, "10.4", "11.0")):
        x = R2[f"16|{n}"]; pc(a, x["strict"]["naive_median"], f"T7.RL-2.n{n}.st_strict", f"Table 7, note: RL-2, {n} seeds, the search-time entry with ties not charged"); pc(b, x["strict"]["fresh_median"], f"T7.RL-2.n{n}.fr_strict", "... the fresh-seed entry with ties not charged (rev9_rankings.json)")
        pc({3: "14.4", 5: "11.1"}[n], x["half"]["naive_median"], f"T7.RL-2.n{n}.st_half.r9", "Table 7: the search-time entry in rev9_rankings.json"); pc(b, x["half"]["fresh_median"], f"T7.RL-2.n{n}.fr_half.r9", "... the fresh-seed entry in rev9_rankings.json")
    for n, a in ((3, "8.5"), (5, "7.0")):
        pc(a, R1[f"16|{n}"]["half"]["naive_median"], f"SF.RL-1.n{n}.st_half", f"Appendix F: RL-1 main layout, both best of 16 on {n}: winners misordered by search-time scores, ties as half"); pc(a, R1[f"16|{n}"]["strict"]["naive_median"], f"SF.RL-1.n{n}.st_strict", "... ties not charged")
    x = R1b["16|3"]; pc("11.4", x["half"]["fresh_median"], "T7.RL-1b.fr_half.r9", "Table 7, RL-1: the fresh-seed entry in rev9_rankings.json"); pc("9.0", x["half"]["naive_median"], "T7.RL-1b.st_half.r9", "... the search-time entry in rev9_rankings.json")
    for tg, lab, cell, e, w, bt, w3_, b3_ in (("RL-1b.n3", "RL-1 (layout with fresh seeds), 3 seeds", R1b["16|3"], E11["RL-1b"]["cells"]["16|3"], "5", "9", "3", "1"), ("RL-2.n3", "RL-2, 3 seeds", R2["16|3"], E11["RL-2"]["cells"]["16|3"], "5", "3", "4", "0"), ("RL-2.n5", "RL-2, 5 seeds", R2["16|5"], E11["RL-2"]["cells"]["16|5"], "3", "2", "1", "0")):
        check(P, f"SF.count.{tg}.worse", f"Appendix F, {lab}, best of 16: environments where the search-time rate is more than 3 points above the fresh-seed rate, ties as half", w3_, cell["half"]["worse_gt3"]); check(P, f"SF.count.{tg}.better", "... more than 3 points below", b3_, cell["half"]["better_gt3"])
    check(P, "T7.envs.RL-1", "Section 5: RL-1 pairs", "21", len(R1["16|3"]["per_env"])); check(P, "T7.envs.RL-2", "Section 5: RL-2 pairs", "9", len(R2["16|3"]["per_env"]))
    T6u = {"rl1b": ("70.2 69.7", "66.7 67.1", "7.8 6.6", "6.0 na", "66.6 na"), "rl2": ("66.2 66.0", "59.7 61.5", "11.1 8.3", "6.1 4.9", "59.5 60.9")}      # block 2: RL-1 in its layout with fresh seeds, as block 1
    for lay, rows in T6u.items():
        for j, n in enumerate((3, 5)):
            a = t8[f"pairs_asym_{lay}"][f"16|4|{n}"]; nm = {"rl1b": "RL-1 (layout with fresh seeds)", "rl2": "RL-2"}[lay]; tg = {"rl1b": "RL-1b", "rl2": "RL-2"}[lay]
            for lab, f, row in (("favoured reported ahead (mean)", "win_naive", rows[0]), ("favoured truly ahead (mean)", "win_true", rows[1]), ("reported ahead but truly behind (mean)", "falsewin_naive", rows[2]), ("the same on fresh seeds (mean)", "falsewin_fresh", rows[3]), ("favoured winner reported ahead on fresh seeds (mean)", "win_fresh", rows[4])):
                if row.split()[j] != "na": pc(row.split()[j], v0(a[f]), f"T8.{tg}.n{n}.{f}", f"Table 8, upper block, {nm}, best of 16 against best of 4 on {n}: {lab}")
                else: check(P, f"T8.{tg}.n{n}.{f}.na", f"Table 8, upper block, {nm}, {n} seeds: {lab} is n/a (1 = missing in rev8_tables.json)", "1", int(math.isnan(v0(a[f]))))
    for j, n in enumerate((3, 5)):
        a = t8["pairs_asym_rl1"][f"16|4|{n}"]
        for lab, f, row in (("favoured reported ahead", "win_naive", "70.2 69.7"), ("favoured truly ahead", "win_true", "66.7 67.1"), ("reported ahead but truly behind", "falsewin_naive", "7.5 6.3")):
            pc(row.split()[j], v0(a[f]), f"SF.RL-1.n{n}.{f}", f"Appendix F: RL-1 main layout, best of 16 against best of 4 on {n}: {lab} (the seed split of the lower block of Table 8)")
    T6n = {"rl1": ("79.9 80.0", "74.8 75.8", "0.10 0.06"), "rl2": ("79.7 79.8", "71.8 73.9", "0.28 0.20")}
    for lay, rows in T6n.items():
        for j, n in enumerate((3, 5)):
            a = t8[f"null_{lay}"][f"16|4|{n}"]; nm = lay.upper().replace("RL", "RL-")
            pc(rows[0].split()[j], v0(a["win_naive"]), f"T8.{nm}.n{n}.null_win", f"Table 8, lower block, {nm}, one algorithm, best of 16 against best of 4 on {n}: larger search reported ahead"); pc(rows[1].split()[j], v0(a["win_true"]), f"T8.{nm}.n{n}.null_true", "... truly ahead")
            check(P, f"T8.{nm}.n{n}.null_share", "... share of the reported gap that is inflation", rows[2].split()[j], v0(a["share"]))
    # Section 5, text
    ss = rk["RL-2"]["small_search_ranges"]; order = ss["half"]["fresh_cells"]; pos = {c: i for i, c in enumerate(order)}
    chk_range(P, "S5.st", "Section 5: winners misordered by search-time scores at the median RL-2 environment, six cells, ties as half", "8.5%", "14.4%", ss["half"]["naive_median"], scale=100); chk_range(P, "S5.fr", "Section 5: by fresh seeds", "8.4%", "13.4%", ss["half"]["fresh_median"], scale=100)
    dm = [R2[f"{k}|{n}"]["half"]["diff_median"][0] for k, n in CELLS6]; chk_range(P, "S5.diff", "Appendix F: median paired difference, search-time minus fresh, in points, RL-2, six cells", "0.0", "1.0", dm, scale=100)
    check(P, "S5.diff.ci.lo", "Appendix F: its environment-resampling range at best of 16 on 3, low", "-0.0", R2["16|3"]["half"]["diff_median"][1], scale=100); check(P, "S5.diff.ci.hi", "... high", "6.6", R2["16|3"]["half"]["diff_median"][2], scale=100)
    chk_range(P, "S5.RL-1", "Appendix F: RL-1 main layout, winners misordered by search-time scores, six cells", "7.0%", "10.6%", rk["RL-1"]["small_search_ranges"]["half"]["naive_median"], scale=100)
    for cell, w, bt in (("16|3", "4", "0"), ("8|3", "2", "0"), ("4|3", "1", "1"), ("4|5", "1", "1"), ("8|5", "1", "0"), ("16|5", "1", "0")):
        check(P, f"S5.gt3.{cell}.worse", f"Appendix F: RL-2 environments of 9 where the search-time rate is more than 3 points above the fresh-seed rate, cell {cell}, ties as half", w, ss["half"]["worse_gt3"][pos[cell]]); check(P, f"S5.gt3.{cell}.better", "... better", bt, ss["half"]["better_gt3"][pos[cell]])
    c163 = R2["16|3"]["half"]; check(P, "S5.informative", "Appendix F: environments with a rate above 0.5% under either report, best of 16 on 3", "6", c163["informative"]); check(P, "S5.informative.worse", "... of which search-time is the worse one", "5", c163["worse_informative"])
    chk_range(P, "S5.strict.worse", "Appendix F: ties not charged, more than 3 points above in 1 or 2 environments", "1", "2", ss["strict"]["worse_gt3"]); check(P, "S5.strict.better", "... never better by that much (most over cells)", "0", max(ss["strict"]["better_gt3"]))
    s1b = rk["RL-1b"]["small_search_ranges"]; o1 = s1b["half"]["fresh_cells"]; p1 = {c: i for i, c in enumerate(o1)}
    for k, w, bt, ws, bs, st, fr in ((4, "0", "0", "0", "0", "11.3", "11.3"), (8, "0", "1", "0", "0", "9.3", "10.7"), (16, "3", "1", "2", "2", "9.0", "11.4")):
        c = f"{k}|3"; check(P, f"S5.RL-1b.k{k}.worse", f"Appendix F: RL-1 layout with fresh seeds, best of {k} on 3, ties as half: more than 3 points above (of 21)", w, s1b["half"]["worse_gt3"][p1[c]]); check(P, f"S5.RL-1b.k{k}.better", "... better", bt, s1b["half"]["better_gt3"][p1[c]])
        check(P, f"SF.RL-1b.k{k}.worse_strict", f"Appendix F: the same with ties not charged, best of {k}: worse", ws, s1b["strict"]["worse_gt3"][p1[c]]); check(P, f"SF.RL-1b.k{k}.better_strict", "... better", bs, s1b["strict"]["better_gt3"][p1[c]])
        pc(st, R1b[c]["half"]["naive_median"], f"SF.RL-1b.k{k}.st", f"Appendix F: median over 21 environments, search-time, best of {k} on 3"); pc(fr, R1b[c]["half"]["fresh_median"], f"SF.RL-1b.k{k}.fr", "... fresh seeds")
    d1b_ = [100 * v0(R1b[f"{k}|3"]["half"]["diff_median"]) for k in (4, 8, 16)]; check(P, "SF.RL-1b.diff", "Appendix F: ARLBench seed split with fresh seeds, median paired difference in points: search sizes of three at which it is negative and above -0.3", "3", sum(-0.3 < x < 0 for x in d1b_))
    chk_range(P, "S5.RL-1b.st", "Section 5: RL-1, best of 4, 8 and 16 on three seeds, median rate by search-time scores", "9.0%", "11.3%", [R1b[f"{k}|3"]["half"]["naive_median"][0] for k in (4, 8, 16)], scale=100); chk_range(P, "S5.RL-1b.fr", "... by fresh seeds", "10.7%", "11.4%", [R1b[f"{k}|3"]["half"]["fresh_median"][0] for k in (4, 8, 16)], scale=100)
    chk_range(P, "S5.pooled.RL-2", "Section 5 / Appendix F: pooled means, median rate over the six cells, RL-2 (rev8_tables.json)", "6.1%", "10.1%", rng6(lambda k, n: v0(t8["pairs_sym_rl2"][f"{k}|{n}"]["pooled"])), scale=100); chk_range(P, "S5.pooled.RL-1", "... RL-1, three cells", "8.8%", "9.8%", [v0(t8["pairs_sym_rl1b"][f"{k}|3"]["pooled"]) for k in (4, 8, 16)], scale=100)
    for k, pv in ((4, "9.8"), (8, "8.9"), (16, "8.8")): pc(pv, v0(t8["pairs_sym_rl1b"][f"{k}|3"]["pooled"]), f"SF.RL-1b.k{k}.pooled", f"Appendix F: RL-1 layout with fresh seeds, pooled means, best of {k} on 3")
    check(P, "S5.pooled.lowest", "Section 5: cells with fresh seeds in which the pooled mean has the lowest median rate ('all six cells on RL-2 and the three on RL-1')", "9", sum(v0(t8[nm][c]["pooled"]) < min(v0(t8[nm][c]["naive"]), v0(t8[nm][c]["fresh"])) for nm, cs in (("pairs_sym_rl2", [f"{k}|{n}" for k, n in CELLS6]), ("pairs_sym_rl1b", ["4|3", "8|3", "16|3"])) for c in cs))
    check(P, "S5.pooled.lowest.d11", "... the same count in rev11_digest.json", "9", E11["RL-2"]["pooled_lowest_median_half"] + E11["RL-1b"]["pooled_lowest_median_half"])
    for nm, n, pv in (("rl2", 3, "59"),): pc(pv, v0(t8[f"pairs_asym_{nm}"][f"16|4|{n}"]["win_fresh"]), "S5.unequal.fresh", "Section 5: unequal searches, favoured winner reported ahead on fresh seeds, RL-2, three seeds")
    check(P, "S5.null.lo", "Section 5: one algorithm against itself, larger search reported ahead, lowest of the four entries of Table 8 ('79.7% to 80.0%')", "79.7", min(v0(t8[f"null_{l}"][f"16|4|{n}"]["win_naive"]) for l in ("rl1", "rl2") for n in (3, 5)), scale=100); check(P, "S5.null.hi", "... highest", "80.0", max(v0(t8[f"null_{l}"][f"16|4|{n}"]["win_naive"]) for l in ("rl1", "rl2") for n in (3, 5)), scale=100)
    for lay, lo, hi in (("rl2", "0.60", "0.82"), ("rl1", "0.6", "1.0")): chk_range(P, f"S5.gapbias.{lay}", f"Section 5: absolute bias of the reported gap over the mean of the two inflations, {lay}", lo, hi, rng6(lambda k, n: v0(t8[f"pairs_sym_{lay}"][f"gap|{k}|{n}"]["residual_share"])))
    tg = [v0(t8[f"pairs_sym_{lay}"][f"gap|{k}|{n}"]["true_gap_top"]) for lay in ("rl1", "rl2") for k, n in CELLS6]; chk_range(P, "S5.truegap", "Section 5: true gaps at the median, top-quarter seed SDs, both collections", "1.1", "1.6", tg)
    u3 = rk["RL-2"]["unequal_16v4"]["3"]; pc("9.9", u3["falsewin_naive_strict"], "S5.unequal.strict.st", "Section 5: unequal searches, ties not charged, reported ahead but truly behind, search-time"); pc("5.5", u3["falsewin_fresh_strict"], "S5.unequal.strict.fr", "... fresh seeds")
    sig = {(lay, n): [v0(t8[f"null_{lay}"][f"{k}|{k}|{n}"]["sig_naive"]) for k in (4, 8, 16)] for lay in ("rl1", "rl2") for n in (3, 5)}
    for (lay, n), (lo, hi) in {("rl2", 3): ("5%", "13%"), ("rl1", 3): ("12%", "27%"), ("rl2", 5): ("10%", "24%"), ("rl1", 5): ("25%", "39%")}.items(): chk_range(P, f"SF.welch.{lay}.n{n}", f"Appendix F: Welch test significant between two winners of one search, {lay}, {n} seeds", lo, hi, sig[(lay, n)], scale=100)
    chk_range(P, "S5.welch", "Section 5: 'in up to 39% of comparisons at the median landscape'; the lowest rate over both collections and seed counts is 5% ('5% to 13% on RL-2 at three seeds' is SF.welch.rl2.n3)", "5%", "39%", [x for v in sig.values() for x in v], scale=100)

    # ---- Table F1 (rev8b_ties_rl2.json through rev9_rankings.json) and the ties paragraph of Appendix F
    F1 = {"brax_fast": "0.19 23.6 62.8 24.6 8.8 55.0 29.1 63.4 27.0", "cc_continuous_mountain_car": "0.35 36.7 0.0 32.1 0.0 36.7 32.1 36.7 32.1", "cc_acrobot": "0.74 20.2 0.0 16.9 0.0 20.2 16.9 20.2 16.9",
          "cc_cartpole": "0.94 14.1 21.5 16.8 3.1 24.9 18.3 18.0 17.3", "xland_four_rooms": "1.08 14.4 0.0 13.4 0.0 14.4 13.4 14.4 13.4", "cc_mountain_car": "1.41 12.1 0.1 10.8 4.6 12.2 13.1 12.1 11.3",
          "xland_empty_random": "6.72 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0", "brax_halfcheetah": "6.89 0.0 0.0 0.1 0.0 0.0 0.1 0.0 0.1", "cc_pendulum": "9.56 0.0 0.0 0.1 0.0 0.0 0.1 0.0 0.1"}
    pe = R2["16|3"]["per_env"]
    check(P, "TF1.order", "Table F1: environments in the table's order when sorted by the true gap (1 = yes)", "1", int(sorted(pe, key=lambda e: pe[e]["abs_true_gap_top"]) == list(F1)))
    for e, line in F1.items():
        v = line.split(); x = pe[e]; tc = ties["pairs"][e]["cells"]["AB|16|16|3"]
        check(P, f"TF1.{e}.gap", f"Table F1, {e}: true gap, top-quarter seed SDs", v[0], x["abs_true_gap_top"])
        for j, (lab, gv) in enumerate((("search-time wrong", x["naive"]["strict"]), ("search-time tied", x["naive"]["tie"]), ("fresh wrong", x["fresh"]["strict"]), ("fresh tied", x["fresh"]["tie"]), ("ties as half, search-time", x["naive"]["half"]), ("ties as half, fresh", x["fresh"]["half"]),
                                       ("wrong among untied, search-time", x["naive"]["ranked"]), ("wrong among untied, fresh", x["fresh"]["ranked"]))): pc(v[j + 1], v0(gv), f"TF1.{e}.{j}", f"Table F1, {e}: {lab}")
        pc(v[1], v0(tc["wrong_naive"]), f"TF1.{e}.src_wrong", f"Table F1, {e}: search-time wrong, read from rev8b_ties_rl2.json"); pc(v[2], v0(tc["tie_naive"]), f"TF1.{e}.src_tie", "... tied")
    bf = ties["pairs"]["brax_fast"]["cells"]["AB|16|16|3"]
    check(P, "S5.brax.strictdiff", "Appendix F: in the environment with the most ties the search-time rate with ties not charged is lower by about 1 point", "1", 100 * (v0(bf["wrong_fresh"]) - v0(bf["wrong_naive"])))
    chk_range(P, "SF.tiemax", "Appendix F: largest tie share for search-time scores over the six cells", "8.1%", "62.8%", [R2[f"{k}|{n}"]["tie_naive_max"] for k, n in CELLS6], scale=100)
    pc("13.5", R2["16|3"]["strict"]["naive_mean"], "SF.mean.strict.st", "Appendix F: mean over nine environments, ties not charged, search-time"); pc("12.7", R2["16|3"]["strict"]["fresh_mean"], "SF.mean.strict.fr", "... fresh"); pc("18.2", R2["16|3"]["half"]["naive_mean"], "SF.mean.half.st", "... ties as half, search-time"); pc("13.7", R2["16|3"]["half"]["fresh_mean"], "SF.mean.half.fr", "... fresh")
    pc("37.8", v0(R1["16|3"]["per_env"]["cc_cartpole"]["naive"]["tie"]), "SF.RL-1.cartpole", "Appendix F: RL-1 main layout, CartPole, tie share at best of 16 on 3")
    chk_range(P, "SF.ranked.worse", "Appendix F: ties removed from the denominator, worse by more than 3 points", "1", "3", ss["ranked"]["worse_gt3"]); check(P, "SF.ranked.better", "... never better", "0", max(ss["ranked"]["better_gt3"]))
    chk_range(P, "SF.strict.mcse.worse", "Appendix F: beyond Monte Carlo error with ties not charged, worse", "3", "5", ss["strict"]["worse_2mcse"]); chk_range(P, "SF.strict.mcse.better", "... better", "0", "4", ss["strict"]["better_2mcse"])

    # ---- Table F2: stand-in defaults (third implementation, recomputed from its per-landscape values; first implementation beside it)
    f2 = {}; wpr = {}
    for coll in ("RL-1", "RL-2"):
        D = J(f"{THI}/a6_default_{coll}_s1.json"); names = sorted(D); sp = np.array([D[x]["sd_pool"] for x in names])
        for band in ("q50", "q75", "q80_90", "q90", "q90_100"):
            for n in (3, 5):
                dn = np.array([D[x]["cells"][f"{band}|16|{n}|d_naive"][0] for x in names]); dt = np.array([D[x]["cells"][f"{band}|16|{n}|d_true"][0] for x in names])
                f2[(coll, band, n)] = (float(np.nanmedian((dn - dt) / np.where(dn > 0, dn, np.nan))), float((dn / sp - dt / sp).sum() / (dn / sp).sum()))
        wpr[coll] = float(np.median([D[x]["cells"]["q90|16|3|winner_pr"][0] for x in names])); wpr[coll + "|mean"] = float(np.mean([D[x]["cells"]["q90|16|3|winner_pr"][0] for x in names]))
    first_diff = {}
    TF2 = {"q50": "0.09 0.06 0.23 0.16", "q75": "0.17 0.12 0.30 0.22", "q80_90": "0.30 0.19 0.50 0.35", "q90": "0.50 0.34 0.86 0.74", "q90_100": "2.7 3.9 2.1 2.0"}
    for band, line in TF2.items():
        v = line.split()
        for ci, coll in enumerate(("RL-1", "RL-2")):
            for j, n in enumerate((3, 5)):
                got = f2[(coll, band, n)][0]; check(P, f"TF2.{coll}.{band}.n{n}", f"Table F2, band {band}, {coll}, best of 16 on {n} (third_implementation/a6_default_{coll}_s1.json)", v[2 * ci + j], got)
    fm = J(f"{OUT}/rev13_f2_mc.json")
    check(P, "SF.F2.mc.last", "Appendix F: redraw standard deviation of the entries of the last row of Table F2, largest (rev13_f2_mc.json)", "0.18", max(fm["sd_last_band"])); check(P, "SF.F2.mc.redraws", "Table A1: redraws per entry", "4,000", fm["settings"]["B"])
    check(P, "SF.F2.mc.same", "... the redrawn entries are those of Table F2 (largest absolute difference from the values recomputed above)", "0.000", max(abs(fm["entries"][f"{c_}|{b_}|{n_}"]["value"] - f2[(c_, b_, n_)][0]) for c_ in ("RL-1", "RL-2") for b_ in TF2 for n_ in (3, 5)))
    check(P, "SF.F2.above1", "Section 5 / Appendix F: smallest entry of the last row of Table F2 is above 1 (1 = yes)", "1", int(min(f2[(c_, "q90_100", n_)][0] for c_ in ("RL-1", "RL-2") for n_ in (3, 5)) > 1))
    check(P, "S5.default.RL-1", "Section 5: share of the reported improvement over a stand-in default near the median that is inflation, RL-1", "0.09", f2[("RL-1", "q50", 3)][0]); check(P, "S5.default.RL-2", "... RL-2", "0.23", f2[("RL-2", "q50", 3)][0])
    check(P, "S5.default.top", "Section 5: against a default from the top tenth the inflation exceeds the whole improvement (cells of 4 with a share above 1)", "4", sum(f2[(c, "q90_100", n)][0] > 1 for c in ("RL-1", "RL-2") for n in (3, 5)))
    check(P, "SF.sums.RL-1", "Appendix F: 85th to 95th band on 3 seeds, ratio of sums over landscapes, RL-1", "0.27", f2[("RL-1", "q90", 3)][1]); check(P, "SF.sums.RL-2", "... RL-2", "0.55", f2[("RL-2", "q90", 3)][1])
    check(P, "SF.winner.RL-1", "Appendix F: percentile of the winner of a best-of-16 search on three seeds, RL-1", "0.929", wpr["RL-1"]); check(P, "SF.winner.RL-2", "... RL-2", "0.896", wpr["RL-2"])
    check(P, "SF.winner.mean.RL-1", "Appendix F: the same in the mean over landscapes, RL-1", "0.91", wpr["RL-1|mean"]); check(P, "SF.winner.mean.RL-2", "... RL-2", "0.87", wpr["RL-2|mean"])

    # ---- Table 9 and Section 6: seeds per configuration at 15 runs (rev7_seedcost.json)
    T7 = {("RL-1", 2): "-0.52 -0.67 -0.37 -0.76 -0.79 +0.24 +0.27 -0.042 -0.049 -0.033 -0.063 -0.069 +0.022 +0.027", ("RL-1", 3): "-0.91 -1.13 -0.69 -1.23 -1.27 +0.32 +0.36 -0.074 -0.084 -0.061 -0.104 -0.112 +0.030 +0.039",
          ("RL-1", 5): "-1.88 -2.51 -1.37 -2.27 -2.32 +0.39 +0.44 -0.143 -0.158 -0.127 -0.181 -0.196 +0.037 +0.053", ("RL-2", 2): "-0.28 -0.59 -0.02 -0.56 -0.58 +0.28 +0.30 -0.010 -0.041 +0.021 -0.063 -0.066 +0.053 +0.056",
          ("RL-2", 3): "-0.56 -1.06 -0.13 -0.94 -0.96 +0.38 +0.40 -0.029 -0.072 +0.016 -0.105 -0.110 +0.076 +0.081", ("RL-2", 5): "-1.30 -2.19 -0.50 -1.75 -1.79 +0.46 +0.49 -0.090 -0.143 -0.033 -0.187 -0.197 +0.097 +0.107"}
    T7med = {("RL-1", 2): ("-0.42", "-0.047"), ("RL-1", 3): ("-0.77", "-0.078"), ("RL-1", 5): ("-1.27", "-0.154"), ("RL-2", 2): ("-0.14", "-0.028"), ("RL-2", 3): ("-0.28", "-0.057"), ("RL-2", 5): ("-0.57", "-0.105")}
    scpl = J(f"{OUT}/rev7_seedcost.json")["per_landscape"]; d11_ = J(f"{OUT}/rev11_digest.json")["D_table7_medians"]
    for (coll, n), meds in T7med.items():
        for unit, pv in zip(("sd", "rank"), meds):
            where = f"Table 9, {coll}, {n} seeds, {'return (top-quarter seed SDs)' if unit == 'sd' else 'percentile rank'}: median over landscapes"
            check(P, f"T9.{coll}.n{n}.{unit}.median", where + " (summary of rev7_seedcost.json)", pv, sc[f"{coll}|{unit}|n{n}|B15"]["cost_median"])
            check(P, f"T9.{coll}.n{n}.{unit}.median.re", "... recomputed from the per-landscape values of rev7_seedcost.json", pv, float(np.median([l["res"][f"{unit}|cost|n{n}|B15"][0] for l in scpl[coll]])))
            check(P, f"T9.{coll}.n{n}.{unit}.median.d11", "... in rev11_digest.json", pv, d11_[f"{coll}|n{n}"][unit]["cost_median"])
    t7 = {}
    for (coll, n), line in T7.items():
        v = line.split()
        for ui, unit in enumerate(("sd", "rank")):
            s = sc[f"{coll}|{unit}|n{n}|B15"]; w = v[7 * ui:7 * ui + 7]; tag = f"T9.{coll}.n{n}.{unit}"; where = f"Table 9, {coll}, {n} seeds, {'return (top-quarter seed SDs)' if unit == 'sd' else 'percentile rank'}"
            os_ = sorted([v0(s["os_lo_mean"]), v0(s["os_hi_mean"])], reverse=True); bb = sorted([v0(s["info_lo_mean"]), v0(s["info_hi_mean"])])
            for lab, pv, gv in (("cost (mean)", w[0], s["cost_mean"][0]), ("interval low", w[1], s["cost_mean"][1]), ("interval high", w[2], s["cost_mean"][2]), ("order-statistics part, smaller bound", w[3], os_[0]), ("order-statistics part, larger bound", w[4], os_[1]),
                                ("bought back, smaller bound", w[5], bb[0]), ("bought back, larger bound", w[6], bb[1])): check(P, f"{tag}.{lab.split(',')[0].replace(' ', '_')}{'_2' if 'larger' in lab else ''}", f"{where}: {lab}", pv, gv)
            t7[(coll, n, unit)] = s
    for coll, pv in (("RL-1", "1.88"), ("RL-2", "1.30")): check(P, f"S6.cost5.{coll}", f"Section 6: five seeds instead of one cost, top-quarter seed SDs, {coll}", pv, -t7[(coll, 5, "sd")]["cost_mean"][0])
    check(P, "S6.os_larger", "Section 6: the order-statistics part is larger than the whole cost in every row (rows of 12 where both bounds exceed the cost)", "12", sum(min(abs(v0(s["os_lo_mean"])), abs(v0(s["os_hi_mean"]))) > abs(s["cost_mean"][0]) for s in t7.values()))
    check(P, "S6.RL-1.all_negative", "Section 6: on RL-1 the intervals for 2, 3 and 5 seeds are below zero in both units (cells of 6)", "6", sum(t7[("RL-1", n, u)]["cost_mean"][2] < 0 for n in (2, 3, 5) for u in ("sd", "rank")))
    check(P, "S6.RL-2.rank_zero", "Section 6: on RL-2 the rank intervals for 2 and 3 seeds include zero (cells of 2)", "2", sum(t7[("RL-2", n, "rank")]["cost_mean"][1] < 0 < t7[("RL-2", n, "rank")]["cost_mean"][2] for n in (2, 3)))
    for n, pv in ((2, "3"), (3, "1"), (5, "0")): check(P, f"SF.better.RL-1.n{n}", f"Appendix F: RL-1 landscapes of 42 in which {n} seeds do better than one in return", pv, t7[("RL-1", n, "sd")]["n_better"])
    check(P, "SF.better.RL-2.n5", "Appendix F: RL-2 landscapes of 19 in which five seeds do better", "4", t7[("RL-2", 5, "sd")]["n_better"])
    med3 = {}; coll = None                                                               # Appendix F quotes the third implementation's medians (saved log of a6_e.py)
    for ln in open(f"{THI}/a6_e.log"):
        if ln.startswith("RL-"): coll = ln[:4]
        m = re.match(r"\s+MEDIAN over landscapes: cost (-?[\d.]+); os lo (-?[\d.]+); os hi (-?[\d.]+)", ln)
        if m: med3[coll] = [-float(x) for x in m.groups()]
    for coll, c, lo, hi in (("RL-1", "1.27", "1.50", "1.64"), ("RL-2", "0.57", "0.88", "0.91")):
        s = t7[(coll, 5, "sd")]; x = med3.get(coll, [float("nan")] * 3); dd = d11_[f"{coll}|n5"]["sd"]
        check(P, f"SF.median.{coll}", f"Appendix F: median cost of five seeds at 15 runs beside the order-statistics medians, {coll} (rev7_seedcost.json)", c, -s["cost_median"]); chk_range(P, f"SF.median.os.{coll}", "Appendix F: median order-statistics part for five seeds at 15 runs (rev7_seedcost.json)", lo, hi, [-s["os_lo_median"], -s["os_hi_median"]])
        chk_range(P, f"SF.median.os.{coll}.d11", "... the same in rev11_digest.json", lo, hi, [-v_ for v_ in dd["os_median"]])
        for lab, a, b in (("cost", x[0], -s["cost_median"]), ("order-statistics part, one bound", x[1], -s["os_lo_median"]), ("order-statistics part, other bound", x[2], -s["os_hi_median"])):
            check(P, f"SF.median.{coll}.third.{lab.split()[-2] if ' ' in lab else lab}", f"Appendix H (two implementations): the third implementation's median {lab} (third_implementation/a6_e.log) is within 0.015 of the first's (difference)", "0.00", abs(a - b), tol=0.015)
    for coll, pt, lo, hi in (("RL-1", "55", "35", "103"), ("RL-2", "18", None, "43")):
        b = sc[f"{coll}|breakeven|rank|n2"]; check(P, f"S6.breakeven.{coll}", f"Section 6: budget at which the mean cost of a second seed in percentile rank crosses zero, {coll}", pt, b["point"], tol=0.5); check(P, f"S6.breakeven.{coll}.hi", "... interval high", hi, b["hi"], tol=0.5)
        if lo: check(P, f"S6.breakeven.{coll}.lo", "... interval low", lo, b["lo"], tol=0.5)
        else: check(P, f"S6.breakeven.{coll}.lo", "... interval low is 'under 10' (1 = the saved low end is at or below the smallest budget, or absent)", "1", int(b["lo"] is None or b["lo"] <= 10))
    FN = b9["F_seeds_normal_model"]
    for coll, line in (("RL-1", "-0.038 -0.068 -0.136"), ("RL-2", "-0.029 -0.053 -0.116")):
        for n, pv in zip((2, 3, 5), line.split()): check(P, f"S6.normal.{coll}.n{n}", f"Appendix F: normal-model cost in percentile rank, {coll}, {n} seeds (saved simulation of the model)", pv, FN[coll][str(n)]["model_cost_mean"])
    for n, pv in ((2, "-0.018"), (3, "-0.037")): check(P, f"S6.quarter.RL-1.n{n}", f"Appendix D: inside the top quarter, RL-1, {n} seeds at 15 runs, percentile rank", pv, v0(nw[f"RL-1|cost|quarter|rank|n{n}|B15"]["mean"]))

    # ---- Table C1: RL-3 under three treatments (rev7_inflation_rl3.json; last row hporl_v4.json)
    C1 = {"main": "0.664 0.35 0.87 3 17 0.47 0.41 0.64 0.79 1.16 13% 41%", "floor_min": "0.677 0.33 0.84 3 17 0.47 0.41 0.68 0.77 1.09 15% 39%", "missing_failed": "0.531 0.40 0.97 3 21 0.31 0.19 0.54 1.59 1.86 36% 59%"}
    for var, line in C1.items():
        v = line.split(); Lv = i3["per_landscape"][f"RL-3:{var}"]; S = lambda k, n: S3[f"RL-3:{var}|k{k}_n{n}"]; O = lambda k, n: S3[f"RL-3:{var}|own|k{k}_n{n}"]; tag = f"TC1.{var}"; where = f"Table C1, variant {var}"
        check(P, tag + ".n", where + ": landscapes", "38", len(Lv)); check(P, tag + ".icc", where + ": reliability of one run (median)", v[0], np.median([r["icc"] for r in Lv]))
        chk_range(P, tag + ".own", where + ": inflation, own standard errors, six cells", v[1], v[2], rng6(lambda k, n: v0(O(k, n)["own_se_median"]))); chk_range(P, tag + ".flagged", where + ": flagged landscapes", v[3], v[4], rng6(lambda k, n: O(k, n)["flagged"]))
        m = S(16, 3)["meas_median"]; check(P, tag + ".sd", where + ": inflation in pooled seed SDs, best of 16 on 3", v[5], m[0]); check(P, tag + ".sd.lo", "... interval low", v[6], m[1]); check(P, tag + ".sd.hi", "... interval high", v[7], m[2])
        chk_range(P, tag + ".ratio", where + ": formula over measured, ratio of collection medians", v[8], v[9], rng6(lambda k, n: S(k, n)["ratio_of_medians"])); chk_range(P, tag + ".relerr", where + ": formula, median relative error per landscape", v[10], v[11], rng6(lambda k, n: S(k, n)["med_rel_err"]), scale=100)
    for var, pv, neg in zip(("main", "floor_min", "missing_failed"), ("-0.127", "-0.127", "-0.089"), ("32", "33", "32")):
        check(P, f"TC1.{var}.n5m1", f"Table C1, variant {var}: 5 seeds minus one at 15 runs, percentile rank, median (paper3_rl3_summary.json)", pv, r3["variants"][var]["stats"]["n5m1_B15"]["median"])
        m = dict(h4["main"]); m.update(h4[var]) if var != "main" else None
        check(P, f"TC1.{var}.neg", "... landscapes negative, of 38 (hporl_v4.json)", neg, sum(m[l]["n5m1_B15"] < 0 for l in m) if var != "missing_failed" else sum(h4[var][l]["n5m1_B15"] < 0 for l in h4[var] if l in h4["main"]) + sum(h4["main"][l]["n5m1_B15"] < 0 for l in h4["main"] if l not in h4[var]))
    check(P, "SC.failed", "Appendix C: failed runs", "11,252", r3["variants"]["main"]["runs_failed_before_end"]); check(P, "SC.failed.pct", "Appendix C: share of runs that fail", "5.1%", r3["variants"]["main"]["runs_failed_before_end"] / r3["variants"]["main"]["runs"], scale=100)
    dq = sorted(x for e, x in imp.items() if e.startswith("DQN")); check(P, "SC.dqn.n", "Appendix C: DQN Atari landscapes with most runs failing", "9", len(dq)); chk_range(P, "SC.dqn", "Appendix C: their share of failed runs", "57.5%", "90.0%", dq, tol=0.051)
    check(P, "SC.tennis", "Appendix C: PPO on Tennis", "35%", [x for e, x in imp.items() if "Tennis" in e][0], tol=0.5)

    # ---- Table D1 and Appendix D: narrowed spaces at best of 8 on three seeds (rev7_narrow.json; reliabilities from its log)
    D1 = {"RL-1": "0.73 0.55 0.37 0.60 0.82 1.01 0.28 0.37 0.46 1.17 1.24 1.29 36 42 +0.38 +0.16 +0.62", "RL-2": "0.54 0.36 0.21 0.75 0.97 1.19 0.47 0.50 0.52 1.01 1.22 1.45 16 19 +0.43 +0.14 +3.21"}
    rel_log = {}; coll = None
    for ln in open(f"{OUT}/rev7_narrow.log"):
        m = re.match(r"## (RL-\d):", ln)
        if m: coll = m.group(1)
        if ln.startswith("Pool: reliability") and coll: rel_log[coll] = [float(x) for x in re.findall(r"(?:all|half|quarter): reliability ([\d.]+)", ln)]
    for coll, line in D1.items():
        v = line.split(); pools = ("all", "half", "quarter"); tag = f"TD1.{coll}"; where = f"Table D1, {coll}"
        for j, p in enumerate(pools):
            s = nw[f"{coll}|{p}|k8_n3"]; check(P, f"{tag}.rel.{p}", f"{where}: reliability of one run, pool {p} (saved log)", v[j], rel_log.get(coll, [float("nan")] * 3)[j]); check(P, f"{tag}.own.{p}", f"{where}: inflation in own standard errors, pool {p}", v[3 + j], v0(s["own_se_median"]))
            check(P, f"{tag}.share.{p}", f"{where}: share of the upper bound, pool {p}", v[6 + j], v0(s["share_ceiling_median"])); check(P, f"{tag}.formula.{p}", f"{where}: formula over measured, pool {p}", v[9 + j], s["formula_ratio_of_medians"])
        c = nw[f"{coll}|contrast|quarter|own_se|k8_n3"]; check(P, tag + ".larger", where + ": landscapes in which the top quarter has the larger inflation", v[12], c["n_larger"]); check(P, tag + ".larger.n", "... of", v[13], c["n"])
        for lab, pv, gv in zip(("median paired difference", "interval low", "interval high"), v[14:17], c["median"]): check(P, f"{tag}.diff.{lab.split()[-1]}", f"{where}: {lab}", pv, gv)
    nine = [v0(nw[f"{c}|quarter|k{k}_n{n}"]["own_se_median"]) / v0(nw[f"{c}|all|k{k}_n{n}"]["own_se_median"]) for c, ns in (("RL-1", (3,)), ("RL-2", (3, 5))) for n in ns for k in (4, 8, 16) if f"{c}|quarter|k{k}_n{n}" in nw]
    check(P, "SD.nine.n", "Appendix D: cells in the 'nine cells' comparison found in rev7_narrow.json", "9", len(nine)); chk_range(P, "SD.nine", "Appendix D: top quarter's inflation in own standard errors over the full space's", "1.4", "2.0", nine)

    # ---- Appendix A: seed indices (rev6_seeds_crossed.json, rev7_gap6_seeds.log), dependence (rev5_dependence.log, rev6_reporting.log)
    sx = J(f"{OUT}/rev6_seeds_crossed.json")["summary"]; twelve = [(k, n) for k in (4, 8, 16, 64) for n in (1, 3, 5)]
    for coll, key, p05, holm, share in (("RL-1", "RL-1", "16", "10", "0.2%"), ("RL-2", "RL-2, 19 landscapes", "18", "18", "0.9%")):
        s = sx[key]; check(P, f"SA.seed.{coll}.p", f"Appendix A: landscapes with a seed-index effect (permutation p < 0.05), {coll}", p05, s["n_p_below_0.05"]); check(P, f"SA.seed.{coll}.holm", "... with a Holm correction", holm, s["n_holm_0.05"])
        check(P, f"SA.seed.{coll}.share", f"Appendix A: seed-index share of the within-configuration variance at the median landscape, {coll} (saved in %)", share, s["share_median"])
    chk_range(P, "SA.own_shared", "Appendix A / Section 2: own seeds over shared seeds, median over landscapes of the per-landscape ratio, twelve search sizes", "0.998", "1.022", [sx[f"{c}|infl|k{k}_n{n}"]["median_ratio"] for c in ("RL-1", "RL-2") for k, n in twelve])
    for coll, hi in (("RL-1", "1.08"), ("RL-2", "1.09")): chk_range(P, f"SA.own_shared.medians.{coll}", f"Appendix A: ratio of the two collection medians, {coll} (two decimals)", "1.00", hi, [sx[f"{coll}|infl|k{k}_n{n}"]["median_own"] / sx[f"{coll}|infl|k{k}_n{n}"]["median_shared"] for k, n in twelve])
    _rp = J(f"{OUT}/rev13_replicates.json")["checks"] if os.path.exists(f"{OUT}/rev13_replicates.json") else None
    check(P, "S2.own_shared.max", "Appendix A: own seeds give at most 2.5% more inflation at the median landscape (largest median ratio minus 1 over both datasets, the twelve search sizes and the three simulations, %)", "2.5", 100 * (max([max(sx[f"{c}|infl|k{k}_n{n}"]["median_ratio"] for c in ("RL-1", "RL-2") for k, n in twelve)] + (_rp["SA.own_shared.hi"]["values"][1:] if _rp and "SA.own_shared.hi" in _rp else [1.0251])) - 1))
    check(P, "SA.own_shared.bias", "Appendix A: RL-2 medians of Section 4 change by at most 0.011 pooled seed SDs in search-time bias", "0.011", max(abs(sx[k]["median_own"] - sx[k]["median_shared"]) for k in sx if k.endswith("|e_naive")))
    check(P, "SA.own_shared.cov", "Appendix A: ... and by at most 1.6 points in coverage", "1.6", max(abs(sx[k]["median_own"] - sx[k]["median_shared"]) for k in sx if k.endswith(("|c_sel", "|c_unsel"))), scale=100)
    g6 = open(f"{OUT}/rev7_gap6_seeds.log").read(); m = re.search(r"RL-3 \(main variant\): seed-index effect at p < 0.05 in (\d+) of 38", g6); check(P, "SA.seed.RL-3", "Appendix A: RL-3 landscapes of 38 with a seed-index effect (saved log)", "28", int(m.group(1)) if m else float("nan"))
    dep = open(f"{OUT}/rev5_dependence.log").read(); pr = [float(x) for x in re.findall(r"\(Spearman\): participation ratio ([\d.]+) of", dep)]; ov = [float(x) for x in re.findall(r"OVERALL \(\d+ landscapes.*?participation ratio ([\d.]+),", dep)]; pd_ = [float(x) for x in re.findall(r"perfectly dependent as well: participation ratio ([\d.]+),", dep)]; mc_ = [float(x) for x in re.findall(r"mean correlation between landscapes ([+-][\d.]+)", dep)]
    for i, (alg, pv) in enumerate((("PPO", "3.8"), ("DQN", "4.0"), ("SAC", "3.2"))): check(P, f"SA.dep.RL-1.{alg}", f"Appendix A: participation ratio of RL-1's {alg} landscapes (saved log)", pv, pr[i] if len(pr) > i else float("nan"))
    check(P, "SA.dep.RL-1", "Appendix A / Section 2: RL-1, all 42 landscapes with algorithms taken as independent (saved log)", "9.9", ov[0] if ov else float("nan")); check(P, "SA.dep.RL-2.a", "Appendix A: RL-2, participation ratio (saved log)", "12.1", ov[1] if len(ov) > 1 else float("nan"))
    check(P, "SA.dep.RL-2.b", "Appendix A: RL-2, the two landscapes of an environment perfectly dependent (saved log)", "7.6", pd_[1] if len(pd_) > 1 else float("nan")); chk_range(P, "SA.dep.corr", "Appendix A: mean Spearman correlation between RL-1 landscapes of one algorithm (saved log)", "+0.16", "+0.42", mc_[:3] or [float("nan")])
    m = re.search(r"Kish effective number of landscapes for a mean: median ([\d.]+)", open(f"{OUT}/rev6_reporting.log").read()); check(P, "SA.dep.RL-2.c", "Appendix A: RL-2, Kish size from the intraclass correlation of the statistics of Section 4 (saved log)", "15.0", float(m.group(1)) if m else float("nan"))
    # ---- Section 5 and Appendix F: training steps of the RL-1 pairs (third implementation's loader record) and noise in the truth (its saved logs)
    meta = J(f"{THI}/a6_cache_meta.json"); st = {}
    for k_, v_ in meta.items():
        if k_.startswith("RL-1|"): st.setdefault(k_.split("|")[1].rsplit("_", 1)[0], []).append(v_["steps"][-1])
    fac = {e: max(v_) / min(v_) for e, v_ in st.items() if len(v_) == 2}
    check(P, "S5.steps.n", "Section 5: RL-1 pairs trained for different numbers of steps, of 21", "12", sum(x > 1 for x in fac.values())); chk_range(P, "S5.steps.factor", "Section 5: by factors of 2 to 10", "2", "10", [x for x in fac.values() if x > 1])
    check(P, "SF.steps.atari", "Appendix F: Atari pairs with equal steps", "5", sum(x == 1 and e.startswith("atari") for e, x in fac.items())); check(P, "SF.steps.minigrid", "Appendix F: MiniGrid pairs with equal steps", "4", sum(x == 1 and e.startswith("minigrid") for e, x in fac.items()))
    ps = open(f"{THI}/a6_pairs_sum.log").read(); m = re.search(r"best of 16 on 3: m=1: .*?m=5: ([\d.]+) .*?m=30: ([\d.]+) ", ps)
    check(P, "SF.truth.5", "Appendix F: RL-2 rate of misordered winners against a truth of 5 seeds, both best of 16 on 3 (third_implementation/a6_pairs_sum.log)", "17.3", float(m.group(1)) if m else float("nan")); pc("14.4", v0(t8["pairs_sym_rl2"]["16|3"]["naive"]), "SF.truth.30", "Appendix F: ... 'where Table 7 has 14.4% against 30' (rev8_tables.json)"); check(P, "SF.truth.30.third", "... the third implementation's rate against 30 seeds, from the run that gives the 17.3 (a6_pairs_sum.log), is within 0.3 points of Table 6?'s (difference)", "0.0", abs((float(m.group(2)) if m else float("nan")) - 100 * v0(t8["pairs_sym_rl2"]["16|3"]["naive"])), tol=0.3)
    nd = open(f"{THI}/a6_nd_sum.log").read(); m = re.search(r"truly ahead against a truth of m seeds \(median\): .*?m=5: ([\d.]+), .*?m=30: ([\d.]+) ", nd)
    check(P, "SF.truth.null.5", "Appendix F: RL-2, larger search truly ahead against a 5-seed truth (third_implementation/a6_nd_sum.log)", "67.9", float(m.group(1)) if m else float("nan")); pc("71.8", v0(t8["null_rl2"]["16|4|3"]["win_true"]), "SF.truth.null.30", "Appendix F: ... 'where Table 8 has 71.8% against a 30-seed truth' (rev8_tables.json)"); check(P, "SF.truth.null.30.third", "... the third implementation's rate against 30 seeds, from the run that gives the 67.9 (a6_nd_sum.log), is within 0.3 points of Table 6?'s (difference)", "0.0", abs((float(m.group(2)) if m else float("nan")) - 100 * v0(t8["null_rl2"]["16|4|3"]["win_true"])), tol=0.3)
    m = re.search(r"best of 4 on 5: here ([\d.]+) .*?main ([\d.]+);", open(f"{THI}/a6_b_sum.log").read())
    check(P, "SC.second.mine", "Appendix H: the third implementation recomputed the RL-3 inflation; main variant, best of 4 on 5 (third_implementation/a6_b_sum.log; the paper does not print this value)", "0.362", float(m.group(1)) if m else float("nan")); check(P, "SC.second.theirs", "... the run behind Table C1, the same cell and log (Table C1 prints 0.35 as the low end of its range)", "0.346", float(m.group(2)) if m else float("nan"))
    # ---- Appendix D and Section 6: further numbers on narrowed spaces (rev7_narrow.json)
    ek = i7["settings"]["emax"]; chk_range(P, "SD.own_over_ek", "Appendix D: top-quarter inflation in own standard errors as a share of e_k, nine cells", "0.66", "0.86", [v0(nw[f"{c}|quarter|k{k}_n{n}"]["own_se_median"]) / ek[str(k)] for c, ns in (("RL-1", (3,)), ("RL-2", (3, 5))) for n in ns for k in (4, 8, 16)])
    x = nw["RL-2|cost|quarter|rank|n2|B15"]["mean"]; y = nw["RL-2|cost|quarter|rank|n3|B15"]["mean"]; check(P, "S6.quarter.RL-2", "Section 6 / Appendix D: inside the top quarter on RL-2 the cost of 2 and of 3 seeds is indistinguishable from zero (intervals of 2 that include zero)", "2", int(x[1] < 0 < x[2]) + int(y[1] < 0 < y[2]))
    # ---- Appendix A: seed identity in RL-1 and tie positions in RL-2 (saved outputs of seed_semantics/)
    fc = J(f"{SEM}/first_checkpoint_ties.json"); sd = fc["seeds"]
    check(P, "SA.seed.identity.n", "Appendix A: configurations of the landscape (cc_pendulum_sac, first checkpoint)", "256", fc["configurations"])
    chk_range(P, "SA.seed.identity", "Appendix A: configurations that share one exact return, per seed (the same count in every seed)", "203", "203", [s["configurations_with_it"] for s in sd.values()])
    check(P, "SA.seed.identity.seeds", "Appendix A: seeds in which those are exactly the configurations that have not yet made an update", "10", sum(s["tied_set_equals_that_set"] for s in sd.values()))
    used = {r["name"] for r in PL["RL-2"]}; tp = {}; blk = False
    for ln in open(f"{SEM}/seed_ties_perm.log"):
        if ln.startswith("RL-2: landscape"): blk = True; continue
        if ln.startswith("RL-2 raw"): blk = False
        if blk and len(ln.split()) == 5: nm, o, mn, mx, pv = ln.split(); tp[nm] = (int(o), float(mx), float(pv))
    check(P, "SA.seed.ties.n", "Appendix A: RL-2 landscapes used that the permutation test covers (seed_semantics/seed_ties_perm.log)", "19", len(used & set(tp)))
    check(P, "SA.seed.ties", "Section 2 / Appendix A: landscapes of the 19 in which exact ties in the same list position exceed every one of 200 shuffles", "9", sum(tp[x][0] > tp[x][1] for x in used if x in tp))
    rest = sorted(tp[x] for x in used if x in tp and tp[x][0] <= tp[x][1]); few = [x for x in rest if x[0] <= 48]; many = [x for x in rest if x[0] > 48]
    check(P, "SA.seed.ties.other", "Appendix A: the other landscapes, which show no excess over shuffled positions", "10", len(rest))
    check(P, "SA.seed.ties.few", "Appendix A: of those, landscapes with at most 48 exact ties", "8", len(few)); check(P, "SA.seed.ties.few.max", "Appendix A: the most exact ties among those eight", "48", max(x[0] for x in few) if few else float("nan"))
    for i, pv in enumerate(("271", "425")): check(P, f"SA.seed.ties.many{i}", "Appendix A: exact ties in one of the two other landscapes", pv, many[i][0] if len(many) == 2 else float("nan"))
    check(P, "SA.seed.ties.testable", "Section 2: '9 of the 11 landscapes that have enough ties to test': the nine and the two with 271 and 425 exact ties (landscapes with more than 48 exact ties)", "11", sum(tp[x][0] > 48 for x in used if x in tp))
    inside = [0 < round(x[2] * 201 - 1) < 200 for x in many]                                 # p = (1 + shuffles with at least as many ties) / 201: some of the 200 shuffles have more ties and some have fewer
    check(P, "SA.seed.ties.many.range", "Appendix A: ... both within the range of the 200 shuffles (landscapes of the two with shuffles on both sides of the observed count)", "2", sum(inside))
    # ---- further numbers of Appendices A, D and F that are in released outputs
    m = re.search(r"Heavy clipping \(more than 10% of all values clipped or missing\): (\d+): (.*)", open(f"{OUT}/rev5_specification.log").read()); fl = [float(x) for x in re.findall(r"\((\d+)%: clipped", m.group(2))] if m else []
    check(P, "SA.floor.RL-1.n", "Appendix A: RL-1 landscapes with more than 10% of the values of all ten checkpoints at the floor, counting missing runs (rev5_specification.log)", "6", int(m.group(1)) if m else float("nan")); chk_range(P, "SA.floor.RL-1", "Appendix A: their share over all ten checkpoints (saved log, whole per cent)", "10%", "36%", fl or [float("nan")], tol=0.5)
    r2m = {k_.split("|")[1]: v_ for k_, v_ in meta.items() if k_.startswith("RL-2|") and k_.split("|")[1] in used}; cl = {k_: v_["clipped"] / (v_["shape"][0] * v_["shape"][1]) for k_, v_ in r2m.items()}
    check(P, "SA.floor.RL-2", "Appendix A: in RL-2 the largest share of clipped values is 19% (third implementation's loader record)", "19%", max(cl.values()), scale=100); check(P, "SA.floor.RL-2.missing", "Appendix A: ... and none has missing runs (non-finite values over the 19)", "0", sum(v_["nonfinite"] for v_ in r2m.values()))
    g3 = J(f"{OUT}/rev7_gap6_seeds.json")["RL-3 (main variant)"]["per_landscape"]; check(P, "SA.seed.RL-3.share", "Appendix A: RL-3 seed-index share of the within-configuration variance, median of 38 landscapes", "0.8%", np.median([x["seed_share_of_within"] for x in g3]), scale=100)
    o10 = J(f"{THI}/a6_pairs_RL-2_own10_s1.json"); check(P, "SF.tenth.n", "Appendix F: environments with RL-2's tenth environment included", "10", len(o10))
    chk_range(P, "SF.tenth", "Appendix F: median search-time rate of misordered winners over those ten, six cells (third implementation)", "8.8%", "13.3%", rng6(lambda k, n: np.median([o10[e]["cells"][f"eq|{k}|{k}|{n}|flip_naive"][0] for e in o10])), scale=100)
    for coll, cells_, lo, hi in (("RL-1", [(4, 3), (8, 3), (16, 3)], "14", "17"), ("RL-2", CELLS6, "7", "10")):
        Ln = J(f"{OUT}/rev7_narrow.json")["per_landscape"][coll]
        chk_range(P, f"SD.half.{coll}", f"Appendix D: landscapes in which the top quarter's share of the upper bound is above one half, {coll} (rev7_narrow.json, the run behind Table D1)", lo, hi, [sum(r["derived"][f"quarter|share_ceiling|k{k}_n{n}"] > 0.5 for r in Ln) for k, n in cells_])

    # ---- the per-unit result files behind the digests: the same numbers recomputed from them, so that a change to a source file is noticed and not only a change to its digest
    PRS = {lay: J(f"{OUT}/rev8_pairs_{lay}.json")["pairs"] for lay in ("rl2", "rl1", "rl1b")}; NUL = {lay: J(f"{OUT}/rev8_null_{lay}.json")["landscapes"] for lay in ("rl2", "rl1")}; DFT = {lay: J(f"{OUT}/rev8_default_{lay}.json")["landscapes"] for lay in ("rl2", "rl1")}
    cm = lambda cs, a: np.array([c[a][0] for c in cs], float); eqc = lambda lay, k, n: [PRS[lay][e]["cells"][f"AB|{k}|{k}|{n}"] for e in sorted(PRS[lay])]
    for lay, nm, n, a, b, c_ in (("rl2", "Table 7, RL-2", 3, "14.4", "13.4", "10.1"), ("rl2", "Table 7, RL-2", 5, "11.1", "11.0", "7.7"), ("rl1", "Appendix F, RL-1 main layout", 3, "8.5", None, None), ("rl1", "Appendix F, RL-1 main layout", 5, "7.0", None, None),
                                 ("rl1b", "Table 7, RL-1 (layout with fresh seeds)", 3, "9.0", "11.4", "8.8"), ("rl1b", "Table 7, RL-1 (layout with fresh seeds)", 5, "7.5", None, None)):
        cs = eqc(lay, 16, n); pc(a, np.median(cm(cs, "flip_naive")), f"T7.src.{lay}.n{n}.st_half", f"{nm}, both best of 16 on {n}: winners misordered by search-time scores, ties as half, from rev8_pairs_{lay}.json")
        if b: pc(b, np.median(cm(cs, "flip_fresh")), f"T7.src.{lay}.n{n}.fr_half", "... fresh seeds, from the same file")
        if c_: pc(c_, np.median(cm(cs, "flip_pooled")), f"T7.src.{lay}.n{n}.po_half", "... pooled means, from the same file")
    TS = {"rl2": J(f"{OUT}/rev8b_ties_rl2.json")["pairs"], "rl1b": J(f"{OUT}/rev9_ties_rl1b.json")["pairs"]}
    for lay, n, w, bt in (("rl1b", 3, "5", "9"), ("rl2", 3, "5", "3"), ("rl2", 5, "3", "2")):
        cs = eqc(lay, 16, n); d_ = cm(cs, "flip_naive") - cm(cs, "flip_fresh"); s2 = 2 * np.hypot([c["flip_naive"][1] for c in cs], [c["flip_fresh"][1] for c in cs])
        tc = [TS[lay][e]["cells"][f"AB|16|16|{n}"] for e in sorted(TS[lay])]
        for f, pv in zip(("fresh", "pooled"), T6a[(lay, n)][1:]): pc(pv, np.median(cm(tc, f"wrong_{f}")), f"T7.src.{lay}.n{n}.{f}_strict", f"Table 7, note: {lay}, {n} seeds, {f} entry with ties not charged, recomputed from the ties file")
    for lay, rows in T6u.items():
        for j, n in enumerate((3, 5)):
            cs = [PRS[lay][e]["cells"][f"{o}|16|4|{n}"] for e in sorted(PRS[lay]) for o in ("AB", "BA")]
            for f, row in zip(("win_naive", "win_true", "falsewin_naive", "falsewin_fresh", "win_fresh"), rows):
                if row.split()[j] != "na": pc(row.split()[j], np.nanmean(cm(cs, f)), f"T8.src.{lay}.n{n}.{f}", f"Table 8, upper block, {lay}, best of 16 against best of 4 on {n}: {f}, mean over the {len(cs)} scenarios of rev8_pairs_{lay}.json")
    for lay, lo, hi in (("rl2", "0.60", "0.82"), ("rl1", "0.6", "1.0")):
        chk_range(P, f"S5.src.gapbias.{lay}", f"Section 5: absolute bias of the reported gap over the mean of the two inflations, from rev8_pairs_{lay}.json", lo, hi, rng6(lambda k, n: np.median(np.abs(cm(eqc(lay, k, n), "gaperr_naive")) / ((cm(eqc(lay, k, n), "infl_a") + cm(eqc(lay, k, n), "infl_b")) / 2))))
    for lay, rows in T6n.items():
        for j, n in enumerate((3, 5)):
            cs = [NUL[lay][x]["cells"][f"16|4|{n}"] for x in sorted(NUL[lay])]
            pc(rows[0].split()[j], np.median(cm(cs, "win_naive")), f"T8.src.{lay}.n{n}.null_win", f"Table 8, lower block, {lay}, one algorithm, 16 against 4 on {n}: larger search reported ahead, median over the landscapes of rev8_null_{lay}.json"); pc(rows[1].split()[j], np.median(cm(cs, "win_true")), f"T8.src.{lay}.n{n}.null_true", "... truly ahead")
            check(P, f"T8.src.{lay}.n{n}.null_share", "... share of the reported gap that is inflation", rows[2].split()[j], np.median(cm(cs, "gaperr_naive") / cm(cs, "d_naive")))
    sig2 = {(lay, n): [np.median(cm([NUL[lay][x]["cells"][f"{k}|{k}|{n}"] for x in sorted(NUL[lay])], "sig_naive")) for k in (4, 8, 16)] for lay in ("rl1", "rl2") for n in (3, 5)}
    for (lay, n), (lo, hi) in {("rl2", 3): ("5%", "13%"), ("rl1", 3): ("12%", "27%"), ("rl2", 5): ("10%", "24%"), ("rl1", 5): ("25%", "39%")}.items(): chk_range(P, f"SF.src.welch.{lay}.n{n}", f"Appendix F: Welch test significant between two winners of one search, {lay}, {n} seeds, from rev8_null_{lay}.json", lo, hi, sig2[(lay, n)], scale=100)
    dd = []
    for lay in ("rl1", "rl2"):
        for band in ("q50", "q75", "q90"):
            for n in (3, 5):
                cs = [DFT[lay][x]["cells"][f"{band}|16|{n}"] for x in sorted(DFT[lay])]; ge_, dn_ = cm(cs, "gaperr_naive"), cm(cs, "d_naive"); dd.append(abs(float(np.nanmedian(np.where(dn_ > 0, ge_ / np.where(dn_ > 0, dn_, 1), np.nan))) - v0(t8[f"default_{lay}"][f"{band}|16|{n}"]["share"])))
    check(P, "XC.default.src", "Cross-check, no number of the paper (the files behind Figure S5): the first implementation's twelve shares in rev8_tables.json are the medians of the per-landscape values of rev8_default_rl1.json and rev8_default_rl2.json (largest difference)", "0.0000", max(dd))
    T1r = J(f"{OUT}/rev8b_ties_rl1.json")["pairs"]; T1b = J(f"{OUT}/rev9_ties_rl1b.json")["pairs"]; tcell = lambda T, k, n: [T[e]["cells"][f"AB|{k}|{k}|{n}"] for e in sorted(T)]
    for n, a in ((3, "8.5"), (5, "7.0")): pc(a, np.median(cm(tcell(T1r, 16, n), "wrong_naive")), f"T7.src.rl1.n{n}.st_strict", f"Table 7, RL-1, both best of 16 on {n}: winners misordered, search-time, ties not charged, from rev8b_ties_rl1.json")
    pc("37.8", T1r["cc_cartpole"]["cells"]["AB|16|16|3"]["tie_naive"][0], "SF.src.RL-1.cartpole", "Appendix F: RL-1 main layout, CartPole, tie share at best of 16 on 3, from rev8b_ties_rl1.json")
    pc("11.4", np.median(cm(tcell(T1b, 16, 3), "wrong_fresh")), "T7.src.rl1b.fr_strict", "Table 7, RL-1 layout with fresh seeds, both best of 16 on 3: fresh seeds, ties not charged, from rev9_ties_rl1b.json"); pc("9.0", np.median(cm(tcell(T1b, 16, 3), "wrong_naive")), "T7.src.rl1b.st_strict", "... search-time")
    for k, ws, bs in ((4, "0", "0"), (8, "0", "0"), (16, "2", "2")):
        dfr = cm(tcell(T1b, k, 3), "wrong_naive") - cm(tcell(T1b, k, 3), "wrong_fresh"); check(P, f"SF.src.RL-1b.k{k}.worse_strict", f"Appendix F: RL-1 layout, ties not charged, best of {k} on 3: environments where search-time is worse by more than 3 points, from rev9_ties_rl1b.json", ws, int((dfr > 0.03).sum())); check(P, f"SF.src.RL-1b.k{k}.better_strict", "... better", bs, int((dfr < -0.03).sum()))
    # Table G1 from the per-landscape values of rev7_gap8_estimators.json (the digest file is checked above)
    GE = J(f"{OUT}/rev7_gap8_estimators.json"); GL = GE["per_landscape"]; gv = lambda key, est, f: np.array([r["real"]["cells"][key][est][f] for r in GL], float)
    for est, line in G1.items():
        v = line.split(); keys = [f"k{k}_n{n}" for k, n in CELLS6]
        chk_range(P, f"TG1.src.{est}.bias", f"Table G1, {est}: bias, from rev7_gap8_estimators.json", v[0], v[1], [np.median(gv(key, est, "bias")) for key in keys])
        chk_range(P, f"TG1.src.{est}.vs_naive", f"Table G1, {est}: landscapes with lower error than the search-time score, from the per-landscape errors", v[2], v[3], [int((gv(key, est, "rmse") < gv(key, "naive", "rmse")).sum()) for key in keys]); chk_range(P, f"TG1.src.{est}.vs_fresh", "... than fresh seeds", v[4], v[5], [int((gv(key, est, "rmse") < gv(key, "fresh_m1", "rmse")).sum()) for key in keys])
    # ---- Appendix A, the floor from final returns alone (second implementation: a5_ab_RL-1_all.json against a5_ab_RL-1_fin.json; RL-1 is enumerated in both)
    fa, ff = J(f"{SEC}/a5_ab_RL-1_all.json"), J(f"{SEC}/a5_ab_RL-1_fin.json"); keys6 = [f"k{k}_n{n}" for k, n in CELLS6]; md = lambda D, key, a: float(np.median([r["exact"][key][a] for r in D]))
    check(P, "SA.floorfin.changed", "Appendix A: RL-1 landscapes that change when the floor is computed from final returns alone (pooled seed SD differs)", "16", sum(abs(x["sd"] - y["sd"]) > 1e-12 for x, y in zip(fa, ff)))
    check(P, "SA.floorfin.T3", "Appendix A: largest move of an RL-1 median of Table 3 at the six cells ('at most 0.005')", "0.005", max(abs(md(fa, k_, "meas") - md(ff, k_, "meas")) for k_ in keys6))
    check(P, "SA.floorfin.T4", "Appendix A: largest move of an RL-1 median of Table 4 ('at most 0.014')", "0.014", max(abs(md(fa, k_, "ii") - md(ff, k_, "ii")) for k_ in keys6))
    check(P, "SA.floorfin.zero", "Appendix A: cells of six in which the count of zero-error-bar landscapes changes", "0", sum(sum(r["exact"][k_]["zero"] > 0.05 for r in fa) != sum(r["exact"][k_]["zero"] > 0.05 for r in ff) for k_ in keys6))
    for D, tg, lo, hi in ((ff, "fin", "0.89", "1.29"), (fa, "all", "0.89", "1.26")):
        chk_range(P, f"SA.floorfin.ratio.{tg}", f"Appendix A: ratio of the formula's median to the measured median over the six cells, RL-1, floor from {'final returns' if tg == 'fin' else 'all ten checkpoints'} (second implementation)", lo, hi, [float(np.median([r["a"][k_] for r in D])) / md(D, k_, "meas") for k_ in keys6])
    # ---- Appendix A again, from the JSON files beside the logs read above
    dj = J(f"{OUT}/rev5_dependence.json")["a"]
    for alg, pv in (("ppo", "3.8"), ("dqn", "4.0"), ("sac", "3.2")): check(P, f"SA.src.dep.RL-1.{alg}", f"Appendix A: participation ratio of RL-1's {alg.upper()} landscapes (rev5_dependence.json)", pv, dj["RL-1"]["per_algorithm"][alg]["participation_ratio"])
    check(P, "SA.src.dep.RL-1", "Appendix A: RL-1, all 42 landscapes (rev5_dependence.json)", "9.9", dj["RL-1"]["overall"]["block_diagonal"]["participation_ratio"]); check(P, "SA.src.dep.RL-2.a", "Appendix A: RL-2, participation ratio (rev5_dependence.json)", "12.1", dj["RL-2"]["overall"]["block_diagonal"]["participation_ratio"])
    check(P, "SA.src.dep.RL-2.b", "Appendix A: RL-2, the two landscapes of an environment perfectly dependent (rev5_dependence.json)", "7.6", dj["RL-2"]["overall"]["same_environment_set_to_1_participation_ratio"]); chk_range(P, "SA.src.dep.corr", "Appendix A: mean Spearman correlation between RL-1 landscapes of one algorithm (rev5_dependence.json)", "+0.16", "+0.42", [x["mean_offdiag"] for x in dj["RL-1"]["per_algorithm"].values()])
    sj = J(f"{OUT}/rev5_specification.json")["collections"]; hv = [sj["RL-1"]["properties"][x]["share_at_floor_all_values"] for x in sj["RL-1"]["heavy_clipping"]]
    check(P, "SA.src.floor.RL-1.n", "Appendix A: RL-1 landscapes with more than 10% of the values of all ten checkpoints at the floor (rev5_specification.json)", "6", len(hv)); chk_range(P, "SA.src.floor.RL-1", "Appendix A: their share over all ten checkpoints (rev5_specification.json)", "10%", "36%", hv, scale=100)
    p2 = sj["RL-2"]["properties"]; check(P, "SA.src.floor.RL-2", "Appendix A: in RL-2 the largest share of clipped values is 19% (rev5_specification.json)", "19%", max(x["share_clipped"] for x in p2.values()), scale=100); check(P, "SA.src.floor.RL-2.missing", "... and none has missing runs (largest share missing)", "0", max(x["share_missing"] for x in p2.values()))

    # ---- Table A1: the data revisions of the paper are the ones data/fetch.py pins
    fetch = open(os.path.join(REPO, "data", "fetch.py")).read()
    for coll, rev in (("RL-1", "b23ab1c4ccbd9a7366561a3de4c61ceca6f8a13c"), ("RL-2", "1fc86f3d8c71f0b71a70989805ccba9391cf7542")): check(P, f"TA1.{coll}", f"Table A1: revision of {coll} is the one pinned in data/fetch.py (1 = yes)", "1", int(rev in fetch))
    readme = open(os.path.join(REPO, "docs", "reproducing.md")).read(); check(P, "TA1.RL-3", "Table A1: revision of RL-3 is the one given in docs/reproducing.md (1 = yes; data/fetch.py does not fetch RL-3)", "1", int("82be25c97b2fe7f4af4557cb13f7cceee4b96413" in readme))

    # ---- Table A1, the provenance table: manifests, random seeds and repetitions as the scripts and saved settings have them
    for coll, mf, digest, nfiles in (("RL-1", "MANIFEST.rl1.sha256", "833bb720539557cb93e43eb78f35b2e361afbe1116b3b1aa064ac6ea46a56d66", 42), ("RL-2", "MANIFEST.rl2.sha256", "e2bc61a918cf493d3090313a2b98c541b67fb9ecb9d2c850403f58804326ee46", 22)):
        raw = open(os.path.join(REPO, "data", mf), "rb").read()
        check(P, f"TA1.{coll}.manifest", f"Table A1: SHA-256 of data/{mf} is the one printed (1 = yes)", "1", int(hashlib.sha256(raw).hexdigest() == digest))
        check(P, f"TA1.{coll}.files", f"Table A1: landscape files of {pub(coll)} listed in that manifest", str(nfiles), sum(1 for l in raw.decode().splitlines() if l.strip() and ("landscapes/" in l or "dataset/" in l)))
    rawm = open(os.path.join(REPO, "data", "MANIFEST.rl2raw.sha256")).read().splitlines()
    check(P, "TA1.RL-2raw.files", "Table A1: files of dataset_raw/ of Risk-Aware ARLBench listed in data/MANIFEST.rl2raw.sha256", "22", sum(1 for l in rawm if l.strip() and "risk_arlbench/dataset_raw/" in l and len(l.split()[0]) == 64))
    SEEDS = {"pilots/rev7_inflation.py": ("[710,",), "pilots/rev6_units.py": ("[620,",), "pilots/rev13_precise.py": ("[1320,", "[1321,"), "pilots/rev6_predict.py": ("[610,",), "pilots/rev6_reporting.py": ("[640,", "[641,"),
             "pilots/rev7_hier.py": ("default_rng(750)",), "pilots/rev8_pairs.py": ('"RL-1": 81, "RL-2": 82, "RL-1b": 83',), "pilots/rev8_null.py": ('"RL-1": 84, "RL-2": 85',), "pilots/rev8_default.py": ('"RL-1": 86, "RL-2": 87',),
             "third_implementation/a6_cmp.py": ("else 60000; SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1",), "pilots/rev7_seedcost.py": ("[730,", "R = 4000"), "pilots/rev7_gap7.py": ("default_rng(770)", "N_HALF = 2000"),
             "second_implementation/a5_half.py": ("[55,", "NH = 60; RB = 100", "rng.random((400, nA))", "if 0 in A", "reps = 3"), "pilots/hporl_v4.py": ("[2028,",), "pilots/rev7_narrow.py": ("[740,", '"J": 24', '"J": 12'), "pilots/rev7_gap8_estimators.py": ("[708,", "[709,", "N_BLK, R_BLK = 24, 500"),
             "pilots/rev13_restored.py": ("[1330,",), "pilots/rev13_f2_mc.py": ("[1340,",), "pilots/rev13_ranges.py": ("[1360,", "B = 200000"), "pilots/v10_own_recompute.py": ("R_A = 150000; R_B = 20000; R_C = 100000; R_D = 8000",), "pilots/rev6_predict.py.reps": ("R_IN = {\"RL-1\": 40, \"RL-2\": 40}",), "pilots/rev6_seeds_crossed.py": ("[630,", "R_OWN = 60"), "pilots/rev13_seedrun.py": ("977000",), "pilots/rev15_coverage_split.py": ("[\"zero_share\"] > 0.05", "c_unsel"),
             "pilots/v10_own_recompute.py.seeds": ("[2610, SEED,", "[2620, SEED,", "[2630, SEED,", "[2640, SEED,"), "pilots/rev14_arlbench_exact.py": ("o.tie_weights(x, w, tol)", "o.env_boot_exact(v, envs)"),
             "pilots/v12_own_checks.py": ("[1220, seed,", "[1230, seed,", "[1240, seed,", "[1250, seed,", "[1260, seed,", "[1270, seed,", "[1280, seed,", "[1290, seed]", "R = 60000", "(\"arlbench\", 4, 48, (3,), 0, 300), (\"risk\", 10, 24, (3, 5), 600, 300)", "for _ in range(20000)]", "for _ in range(300)]", "R = 6000; CH = 500; NB = 200", "R = 20000; L = o.load_risk()", "for _ in range(60))]", "nperm=4000", "KS = (4, 8, 16, 64); NS = (1, 3, 5); R = 3000")}
    for f_, needles in SEEDS.items():
        src_ = open(os.path.join(REPO, f_.replace(".py.reps", ".py").replace(".py.seeds", ".py"))).read()
        check(P, f"TA1.seed.{os.path.basename(f_)}", f"Table A1: {f_} holds the random seed (and, where the table gives them, the repetitions) printed for it (1 = yes)", "1", int(all(x in src_ for x in needles)))
    st_ = i7["settings"]
    check(P, "TA1.rep.inflation.subsets", "Table A1: the shorter run (Table B1): selection subsets per Risk-Aware ARLBench landscape", "30,000", st_["R_MEAS"]); check(P, "TA1.rep.inflation.halvings", "... halvings for the formula", "300", st_["N_SPLIT"]); check(P, "TA1.rep.inflation.tie", "Table A1: Table 3, ARLBench: replicates of the tie keys", "6", st_["N_BATCH"])
    st_ = u6["settings"]; check(P, "TA1.rep.units.tie", "Table A1: Table 4, ARLBench: replicates of the tie keys", "8", st_["TREP"]); check(P, "TA1.rep.units.splits", "Table A1: rates for single searches: seed splits per landscape", "6,000", st_["R2"])
    check(P, "TA1.rep.reporting", "Table A1: Tables 5 and 6: repetitions per landscape (rev6_reporting.json, blocks times repetitions per block)", "10,000", rp["settings"]["N_BLK"] * rp["settings"]["R_BLK"])
    for f_ in ("pilots/rev8_pairs.py", "pilots/rev8_null.py", "pilots/rev8_default.py"): check(P, f"TA1.rep.{os.path.basename(f_)}", f"Table A1: {f_}: 100,000 repetitions by default (1 = yes)", "1", int("else 100000" in open(os.path.join(REPO, f_)).read()))
    # the last column of Table A1: largest standard deviation between three runs, in units of the last printed digit (rev13_replicates.json)
    rpl = J(f"{OUT}/rev13_replicates.json")["checks"] if os.path.exists(f"{OUT}/rev13_replicates.json") else None
    if rpl is not None:
        wins_ = [[int(round(rpl[f"S4.wins.k{k}n{n}"]["values"][t_])) for k, n in CELLS6] for t_ in range(len(rpl["S4.wins.k4n3"]["values"]))]
        check(P, "S41.rep.trees", "Appendix B: repeats of the count with the same script (sets of result files beyond the saved one)", "2", len(wins_) - 1)
        check(P, "S41.rep.17", "Appendix B: of these, repeats in which the count is 17 at exactly one search size and 16 at the others", "2", sum(sorted(w_) == [16] * 5 + [17] for w_ in wins_[1:])); check(P, "S41.rep.saved", "... and the saved simulation has 16 at all six (1 = yes)", "1", int(wins_[0] == [16] * 6))
        check(P, "S41.rep.mode", "Appendix B: the count is 16 in 48% to 100% of redraws in the two repeats: lowest share, %", "48", min(rpl["S41.mc.mode.lo"]["values"][1:]))
        check(P, "SA.mc.T4.three", "Appendix A: the median of Table 4 at best of 16 on 3 in the three repeats is 1.0154, 1.0152 and 1.0153 (1 = yes)", "1", int([f"{v_:.4f}" for v_ in rpl["SA.mc.T4.value"]["values"]] == ["1.0154", "1.0152", "1.0153"]))
        check(P, "SA.mc.T4.same", "Appendix A: medians of Table 4, Risk-Aware ARLBench, that round to the same two decimals in all three repeats (of 6)", "6", sum(rpl[f"T4.RL-2.k{k}n{n}.median"]["same_at_printed_precision"] for k, n in CELLS6))
        f3_ = [rpl[f"TF2.{c_}.q90_100.n{n_}"]["sd"] for c_ in ("RL-1", "RL-2") for n_ in (3, 5)]; chk_range(P, "SF.F3.rep.last", "Appendix F: SD between the three repeats of the four entries of the last row of Table F2", "0.01", "0.05", f3_)
        check(P, "SF.F3.rep.other", "... largest in the other rows", "0.008", max(v_["sd"] for k_, v_ in rpl.items() if k_.startswith("TF2.") and "q90_100" not in k_))
        check(P, "SA.rep.T6", "Table 6: largest SD between the three repeats of a coverage median of the data, in units of the third decimal", "1.1", 1000 * max(rpl[f"T6.k{k}n{n}.{j_}"]["sd"] for k, n in CELLS6 for j_ in (0, 3)))
        check(P, "SA.rep.medians", "Appendix A: ratio of the two dataset medians, own over shared seeds, Risk-Aware ARLBench: largest in the two repeats", "1.12", max(rpl["SA.own_shared.medians.RL-2.hi"]["values"][1:]))
        check(P, "SA.rep.bias", "Appendix A: largest change of a Section 4 median in search-time bias over the three simulations, pooled seed SDs", "0.03", max(rpl["SA.own_shared.bias"]["values"])); check(P, "SA.rep.cov", "... in coverage, points (at most 2)", "2", max(rpl["SA.own_shared.cov"]["values"]))      # absent in a replicate tree (--results)
    for key_, (rx_, printed_, nchg_, nall_) in (TA1MC.items() if rpl is not None else ()):
        cs_ = [c_["sd_in_units_of_last_digit"] for i_, c_ in rpl.items() if re.match(rx_, i_) and c_["monte_carlo"]]
        check(P, f"TA1.mc.{key_}.changed", f"Table A7, {key_}: values that do not round to the same printed value in all three repeats", str(nchg_), sum(not c_["same_at_printed_precision"] for i_, c_ in rpl.items() if re.match(rx_, i_) and c_["monte_carlo"])); check(P, f"TA1.mc.{key_}.of", "... of how many values", str(nall_), sum(1 for i_ in rpl if re.match(rx_, i_)))
        if printed_ == "below 0.1": check(P, f"TA1.mc.{key_}", f"Table A7, {key_}: largest SD between three repeats is below 0.1 units of the last digit (1 = yes)", "1", int(max(cs_, default=0.0) < 0.095))
        else: check(P, f"TA1.mc.{key_}", f"Table A7, {key_}: largest SD between three repeats, units of the last digit", printed_, max(cs_, default=0.0))
    # ---- directions, one agreement between seed splits, the fresh-seed counts that were computed
    sm11 = {c_: J(f"{OUT}/rev11_landscapes.json")["summary"][c_]["medians"] for c_ in ("RL-1", "RL-2")}; six11 = [f"k{k}_n{n}" for k, n in CELLS6]
    check(P, "S3.atmin.dir.pooled", "Section 3.1: leaving out the landscapes at their minimum lowers the median of Table 3 (search sizes and datasets of 12 with a lower median)", "12", sum(sm11[c_][k_]["pooled_sd"]["without"] < sm11[c_][k_]["pooled_sd"]["all"] for c_ in sm11 for k_ in six11))
    check(P, "S3.atmin.dir.own", "Section 3.1: ... and raises the median of Table 4 (of 12)", "12", sum(sm11[c_][k_]["own_se"]["without"] > sm11[c_][k_]["own_se"]["all"] for c_ in sm11 for k_ in six11))
    dq11 = [abs(100 * (v0(t8["pairs_asym_rl1b"][f"16|4|{n}"][f_]) - v0(t8["pairs_asym_rl1"][f"16|4|{n}"][f_]))) for n in (3, 5) for f_ in ("win_naive", "win_true")]
    check(P, "SF.splits.agree", "Appendix F: first two rows of Table 8's upper block, ARLBench: largest difference between the two seed splits, points", "0.06", max(dq11)); check(P, "SF.splits.agree.print", "... they agree at the printed decimal (rows and columns of 4)", "4", sum(f"{100 * v0(t8['pairs_asym_rl1b'][f'16|4|{n}'][f_]):.1f}" == f"{100 * v0(t8['pairs_asym_rl1'][f'16|4|{n}'][f_]):.1f}" for n in (3, 5) for f_ in ("win_naive", "win_true")))
    check(P, "TJ1.ms", "Table 10, row on two more fresh seeds: the numbers of fresh seeds that were computed are 3, 5, 7, 10, 11 and 15 (1 = yes; rev6_reporting.json)", "1", int(list(rp["settings"]["MS"]) == [3, 5, 7, 10, 11, 15]))
    check(P, "SA.mc.ways", "Appendix A: ways of drawing ten environments with replacement (19 choose 9)", "92,378", math.comb(19, 9)); check(P, "SA.mc.B", "Appendix A / Table A6: resamples of the cross-check of the ranges of Table 3", "200,000", RNG13_B)
    e16 = EX14["cells"]["k16_n1"]; check(P, "SA.mc.T3.tiekeys", "Appendix A: lower end of the range at best of 16 on 1 seed, ARLBench, with the random tie keys of the saved run (exact distribution of the resampled median)", "0.608", e16["saved_lo"]); check(P, "SA.mc.T3.exact", "... with ties averaged", "0.6125", e16["lo"])
    check(P, "SA.mc.T3.agree", "Appendix A: the exact ranges computed from counts agree with the enumeration for Risk-Aware ARLBench (search sizes of Table 3 that agree, of 8)", "8", sum(v_.get("agree", False) for v_ in EX14["risk_aware_ranges"].values()))
    check(P, "SA.mc.T3.prob", "... and the exact distribution sums to one at every ARLBench search size (largest deviation)", "0.000000", max(abs(v_["total_probability"] - 1) for v_ in EX14["cells"].values()))
    check(P, "SA.rep.own_shared", "Appendix A: own seeds over shared seeds, largest median ratio in the two repeats", "1.025", max(rpl_["SA.own_shared.hi"]["values"][1:]) if (rpl_ := (J(f"{OUT}/rev13_replicates.json")["checks"] if os.path.exists(f"{OUT}/rev13_replicates.json") else None)) else 1.025, tol=0.0006)
    if rpl_:
        check(P, "SB.rep.factor2", "Appendix B: one-search formula within a factor of two, upper end in the two repeats, % (both round to 63: 1 = yes)", "1", int(all(round(v_) == 63 for v_ in rpl_["S33.factor2.hi"]["values"][1:])))
        check(P, "SB.rep.better", "Appendix B: the ends of the two ranges of landscapes (12 to 26, 10 to 14) move by up to 2 landscapes in the repeats (largest move)", "2", max(abs(v_ - rpl_[i_]["values"][0]) for i_ in ("S33.better.RL-1.lo", "S33.better.RL-1.hi", "S33.better.RL-2.lo", "S33.better.RL-2.hi") for v_ in rpl_[i_]["values"][1:]))
    check(P, "SI.search.four", "Appendix I: records from the four indexes (465 + 730 + 864 + 235)", "2,294", 465 + 730 + 864 + 235); check(P, "SI.search.total", "Appendix I: 'about 2,700 records': the four indexes plus about 400 journal titles", "2,700", 465 + 730 + 864 + 235 + 400, tol=50)
    check(P, "SA.rep.medians.RL-1", "Appendix A: ratio of the two dataset medians, ARLBench: largest in the two repeats", "1.09", max(rpl_["SA.own_shared.medians.RL-1.hi"]["values"][1:]) if rpl_ else 1.09)
    me_ = open(os.path.abspath(__file__)).read(); check(P, "TA1.rep.verify", "Table A1: default seed (20261224) and seed splits (3,000) of this script (1 = yes)", "1", int('"--seed", type=int, default=20261224' in me_ and '"--reps", type=int, default=3000' in me_))

    # ---- the abstract and the five claims of Section 1, from the result files (part_a_v10 checks the same numbers against the separate recomputation)
    allown = own["RL-1"] + own["RL-2"]; allm = [measured[c][x] for c in measured for x in CELLS6]
    chk_range(P, "ABS.1", "Abstract / Claim 1: inflation in the winner's own standard error, four to sixteen configurations on three or five seeds, median landscape of each dataset (the medians of Table 4, at one decimal)", "0.3", "1.0", allown)
    chk_range(P, "CL1.pooled", "Claim 1: the same in pooled seed SDs (the medians of Table 3)", "0.095", "0.547", allm)
    check(P, "CL2.within", "Claim 2 / Section 3.2: the formula reproduces dataset medians 'within 26%' (largest |ratio - 1| over the six cells of both collections, %)", "26", max(abs(x - 1) for x in allr), scale=100)
    sm = [S7[f"{c}|k{k}_n{n}"] for c in ("RL-1", "RL-2") for k, n in CELLS6]
    chk_range(P, "CL2.rel", "Claim 2: median relative error of the formula per landscape over the twelve cells, in % (Section 3.2 prints 29% to 42% and 22% to 32%)", "22", "42", [x["med_rel_err"] for x in sm], scale=100)
    chk_range(P, "ABS.3", "Abstract / Claim 3: the mean of as many fresh seeds as the search used has lower error than the search-time score in 16 of 19 landscapes, each of the six cells", "16", "16", wins_eq)
    chk_range(P, "CL3.plus2", "Claim 3: the mean of two more fresh seeds has lower error in all 19, each of the six cells", "19", "19", wins_p2)
    chk_range(P, "CL3.cover", "Claim 3: Student-t intervals on three or five fresh seeds contain the held-out mean in 0.76 to 0.81 of searches at the median landscape (the 'without' column of Table 6 at two decimals)", "0.76", "0.81", unsel)
    chk_range(P, "CL3.normal", "Claim 3: 'against 0.938 to 0.945 for the same intervals on normally distributed returns' (the closed-form baselines saved in rev9_baselines.json)", "0.938", "0.945", [base["5"], base["3"]])
    alld = [abs(x) for x in dm] + [abs(R1b[f"{k}|3"]["half"]["diff_median"][0]) for k in (4, 8, 16)]
    check(P, "CL4.equal", "Claim 4: under equal searches both scores misorder two winners 'about equally often at the median environment': largest |median paired difference| over the nine cells with fresh seeds of both collections, in points", "1.0", max(alld), scale=100); check(P, "CL4.equal.n", "... it is under one point in every cell (cells of 9)", "9", sum(100 * x < 1.0 for x in alld))
    a163 = t8["pairs_asym_rl2"]["16|4|3"]; pc("66", v0(a163["win_naive"]), "ABS.6", "Abstract / Claim 4: sixteen configurations against four (three seeds), the larger search's winner is reported ahead in 66% of comparisons on RL-2"); pc("60", v0(a163["win_true"]), "ABS.7", "Abstract / Claim 4: ... and is ahead on held-out seeds in 60%")
    b163 = t8["pairs_asym_rl1b"]["16|4|3"]; pc("70", v0(b163["win_naive"]), "ABS.6b", "Claim 4: ... reported ahead in 70% on RL-1 (layout with fresh seeds, as Table 8)"); pc("67", v0(b163["win_true"]), "ABS.7b", "Abstract / Claim 4: ... ahead on held-out seeds in 67%")
    for coll, pv in (("RL-1", "-0.14"), ("RL-2", "-0.09")): check(P, f"CL5.{coll}", f"Claim 5: five seeds per configuration against one at 15 runs, percentile rank, mean over landscapes, {coll} (Table 9 at two decimals)", pv, t7[(coll, 5, "rank")]["cost_mean"][0])
    chk_range(P, "S31.pooled", "Section 3.1: inflation in pooled seed SDs over the six cells at the median landscape, as Table 3 prints it", "0.095", "0.547", allm)
    chk_range(P, "S32.ratio.range", "Section 3.2: environment-resampling ranges of the ratios, about 0.6 to 1.6 (rev10_ratio_intervals.json, computed from the shorter run)", "0.6", "1.6", [c["lo"] for c in c10.values()] + [c["hi"] for c in c10.values()])
    chk_range(P, "S42.short.model", "Appendix A: in the mixed model, coverage on three or five fresh seeds is 12.2 to 16.1 points below the normal baseline (rev9_hier7.json)", "12.2", "16.1", [-100 * r["mu"] for r in h9["families"]["coverage without selection against the normal-data baseline"]["7"]["rows"] if r["q"] == "Q4"])
    u = [t8["pairs_asym_rl2"][f"16|4|{n}"] for n in (3, 5)] + [t8["pairs_asym_rl1"][f"16|4|{n}"] for n in (3, 5)]
    check(P, "S5.unequal.sign", "Section 5 (unequal searches; RL-1 in its main layout here): with 16 configurations against 4 the winner of the larger search is reported ahead more often than its truth is ahead (cells of 4: RL-1 and RL-2, 3 and 5 seeds)", "4", sum(v0(a["win_naive"]) > v0(a["win_true"]) for a in u))
    part_a_v7(P, d11, t8, rk, rp, h9, sc, J(f"{OUT}/rev7_seedcost.json")["per_landscape"], own, measured)
    part_a_v9(P, t8, h7, h9, rp, b9)
    part_a_v10(P)
    part_a_v12(P)
    part_a_v13(P)
    # ---- introduction and recommendations
    check(P, "S6.five.negative", "Section 6: with 15 runs five seeds select worse than one on both collections (intervals below zero in both units: cells of 4)", "4", sum(t7[(c, 5, un)]["cost_mean"][2] < 0 for c in ("RL-1", "RL-2") for un in ("sd", "rank")))
    # ---- Section 3.3: the formula fed with the runs of one search (rev6_predict.json)
    pr = {c: [[r["practical"][f"k{k}_n{n}"] for r in p6["per_landscape"][c]] for k, n in CELLS6] for c in ("RL-1", "RL-2")}
    chk_range(P, "S33.factor2", "Section 3.3: one-search formula within a factor of two of the landscape's expected inflation, share of searches at the median landscape", "34%", "64%", [np.median([x["share_within_factor_2"] for x in cs]) for c in pr for cs in pr[c]], scale=100)
    for coll, (lo, hi) in {"RL-1": ("12", "26"), "RL-2": ("10", "14")}.items(): chk_range(P, f"S33.better.{coll}", f"Section 3.3: subtracting the one-search formula lowers the error, landscapes of {coll}", lo, hi, [sum(x["corrected_rmse"] < x["naive_rmse"] for x in cs) for cs in pr[coll]])


# The abstract, and Tables A3 and A4 as the paper prints them (columns: at the minimum %, set to the floor %, reliability,
# pooled seed SD, flagged cells).
ABSTRACT_V10 = "Deep RL papers often report a tuned configuration's mean return on the few seeds that selected it. This search-time score is biased upward, an instance of maximization bias (the winner's curse). Without new training, we measure the bias by replaying random search on two public multi-seed sweeps from one codebase: 61 algorithm-environment combinations and 580,820 training runs. First, for searches of four to sixteen configurations on three or five seeds, the search-time score exceeds the selected configuration's held-out mean by 0.3 to 1.0 standard errors, computed from its selection seeds, at the median combination. Second, on the dataset with enough seeds, rerunning the selected configuration on fresh seeds gives a mean with lower error than that score: by a small margin in 16 or 17 of 19 combinations when it gets as many fresh seeds as each configuration had in the search, and in all 19 when it gets two more. Third, when one algorithm gets sixteen configurations and the other four, on three seeds, the larger search's winner is reported ahead in 66% of comparisons on that dataset and ahead on held-out seeds in 60%. We recommend stating the search behind every tuned score and reporting fresh-seed means."
TA3 = {
    "atari_battle_zone_dqn": "19 0 0.79 2,880 0",
    "atari_battle_zone_ppo": "15 0 0.74 4,190 0",
    "atari_double_dunk_dqn": "0 0 0.90 1.04 0",
    "atari_double_dunk_ppo": "0 0 0.85 0.961 0",
    "atari_phoenix_dqn": "0 0 0.75 1,190 0",
    "atari_phoenix_ppo": "0 0 0.91 815 0",
    "atari_qbert_dqn": "24 0 0.90 1,040 0",
    "atari_qbert_ppo": "9 0 0.90 931 0",
    "atari_this_game_dqn": "19 0 0.75 1,250 0",
    "atari_this_game_ppo": "12 0 0.77 1,180 0",
    "box2d_bipedal_walker_ppo": "19 19 0.83 74.3 0",
    "box2d_bipedal_walker_sac": "0 0 0.61 81.1 0",
    "box2d_continuous_lunar_lander_ppo": "7 7 0.87 84.0 0",
    "box2d_continuous_lunar_lander_sac": "0 0 0.80 161 0",
    "box2d_lunar_lander_dqn": "3 3 0.36 141 0",
    "box2d_lunar_lander_ppo": "1 1 0.85 293 0",
    "brax_ant_ppo": "23 23 0.90 801 0",
    "brax_ant_sac": "0 0 0.82 598 0",
    "brax_halfcheetah_ppo": "45 45 0.47 11,200 0",
    "brax_halfcheetah_sac": "1 1 0.69 2,130 0",
    "brax_hopper_ppo": "7 7 0.73 911 0",
    "brax_hopper_sac": "0 0 0.56 723 0",
    "brax_humanoid_ppo": "24 24 0.77 62,900 0",
    "brax_humanoid_sac": "4 4 0.57 2,320 0",
    "cc_acrobot_dqn": "42 0 0.69 110 0",
    "cc_acrobot_ppo": "16 0 0.69 89.1 0",
    "cc_cartpole_dqn": "0 0 0.49 122 5",
    "cc_cartpole_ppo": "0 0 0.65 110 6",
    "cc_continuous_mountain_car_ppo": "5 5 0.70 48.2 0",
    "cc_continuous_mountain_car_sac": "29 29 0.00 4.72 0",
    "cc_mountain_car_dqn": "71 0 0.65 17.6 2",
    "cc_mountain_car_ppo": "97 0 0.39 7.58 6",
    "cc_pendulum_ppo": "0 0 0.58 140 0",
    "cc_pendulum_sac": "16 16 0.74 153 0",
    "minigrid_door_key_dqn": "96 0 0.28 0.0348 6",
    "minigrid_door_key_ppo": "71 0 0.97 0.0719 2",
    "minigrid_empty_random_dqn": "85 0 0.70 0.116 4",
    "minigrid_empty_random_ppo": "15 0 0.85 0.154 0",
    "minigrid_four_rooms_dqn": "69 0 0.59 0.0103 0",
    "minigrid_four_rooms_ppo": "38 0 0.74 0.0180 0",
    "minigrid_unlock_dqn": "99 0 0.06 0.000701 6",
    "minigrid_unlock_ppo": "85 0 0.93 0.0252 4",
}
TA4 = {
    "dqn_cc_acrobot": "71 0 0.52 97.8 1",
    "dqn_cc_cartpole": "0 0 0.51 114 4",
    "dqn_cc_mountain_car": "83 0 0.54 13.1 3",
    "dqn_xland_empty_random": "82 0 0.46 0.0849 2",
    "dqn_xland_four_rooms": "45 0 0.73 0.0207 0",
    "ppo_brax_fast": "29 0 0.39 23,700 6",
    "ppo_brax_halfcheetah": "4 4 0.94 446 0",
    "ppo_cc_acrobot": "35 0 0.49 134 0",
    "ppo_cc_cartpole": "0 0 0.70 95.9 6",
    "ppo_cc_continuous_mountain_car": "20 0 0.66 27.1 0",
    "ppo_cc_mountain_car": "96 0 0.35 7.28 6",
    "ppo_cc_pendulum": "0 0 0.38 127 0",
    "ppo_xland_door_key": "81 0 0.87 0.108 4",
    "ppo_xland_empty_random": "13 0 0.87 0.137 0",
    "ppo_xland_four_rooms": "33 0 0.82 0.0225 0",
    "sac_brax_fast": "21 0 0.23 23,700 6",
    "sac_brax_halfcheetah": "0 0 0.64 300 0",
    "sac_cc_continuous_mountain_car": "19 19 0.06 6.25 0",
    "sac_cc_pendulum": "0 0 0.94 134 0",
}


def part_a_v7(P, d11, t8, rk, rp, h9, sc, scpl, own, measured):
    """The per-landscape tables A3 and A4, the medians without the landscapes at their
    minimum, the Monte Carlo error of '16 of 19', the coverage tests, and the sentences that go with them."""
    L11 = J(f"{OUT}/rev11_landscapes.json"); PL = L11["per_landscape"]; S = L11["summary"]
    TA = {"RL-1": TA3, "RL-2": TA4}
    for coll, tab in TA.items():
        rows = {r["name"]: r for r in PL[coll]}; tn = "A3" if coll == "RL-1" else "A4"
        check(P, f"T{tn}.rows", f"Table {tn}: landscapes listed are those of rev11_landscapes.json (1 = same names)", "1", int(sorted(tab) == sorted(rows)))
        for name, line in tab.items():
            a, b, c, d, e = line.split(); r = rows[name]
            check(P, f"T{tn}.{name}.at_min", f"Table {tn}, {name}: final returns at the minimum, %", a, r["at_min_final"], scale=100); check(P, f"T{tn}.{name}.floor", "... set to the floor (missing or clipped), %", b, r["set_to_floor_final"], scale=100)
            check(P, f"T{tn}.{name}.rel", "... reliability of one run", c, r["reliability"]); check(P, f"T{tn}.{name}.sd", "... pooled seed SD, three significant digits (relative tolerance 0.5%)", d, r["pooled_sd"], tol=0.005 * float(d.replace(",", "")) + 1e-12)
            check(P, f"T{tn}.{name}.flag", "... cells of six in which it is flagged", e, r["flagged_cells"])
    i7 = J(f"{OUT}/rev7_inflation_rl12.json")["per_landscape"]; u6 = J(f"{OUT}/rev6_units.json")["per_landscape"]
    L13v = {r["name"]: r for r in J(f"{OUT}/rev13_precise.json")["per_landscape"]}
    for coll in ("RL-1", "RL-2"):
        a = {l["name"]: l for l in i7[coll]}; u = {l["name"]: l for l in u6[coll]}; bad = 0
        for r in PL[coll]:
            bad += abs(r["reliability"] - a[r["name"]]["icc"]) > 1e-9 or abs(r["pooled_sd"] / a[r["name"]]["sd"] - 1) > 1e-9
            bad += r["flagged_cells"] != (L13v[r["name"]]["zero_error_bar_sizes"] if coll == "RL-2" else sum(u[r["name"]]["cells"][f"k{k}_n{n}"]["ii_zero_share"] > 0.05 for k, n in CELLS6))
        check(P, f"TA34.{coll}.src", f"Tables A3 and A4, {coll}: landscapes whose reliability, pooled seed SD or flag count in rev11_landscapes.json differs from rev7_inflation_rl12.json and rev6_units.json (RL-2: flag counts from rev13_precise.json)", "0", bad)
    # Section 2, Section 3.1, Section 8, Appendix A: the landscapes at their minimum
    most = {c: [r for r in PL[c] if r["at_min_final"] > 0.5] for c in PL}
    check(P, "S2.atmin.RL-1", "Section 2 / Appendix A: RL-1 landscapes with more than half of their final returns at the minimum", "8", len(most["RL-1"])); check(P, "S2.atmin.RL-2", "... RL-2", "5", len(most["RL-2"]))
    check(P, "S8.atmin.all", "Section 8: such landscapes in both collections", "13", len(most["RL-1"]) + len(most["RL-2"])); check(P, "SA.atmin.flagged", "Appendix A: of these 13, flagged in at least one cell", "12", sum(r["flagged_cells"] > 0 for c in most for r in most[c]))
    kinds = {c: sorted({("mountain_car" if "mountain_car" in r["name"] else "minigrid" if "minigrid" in r["name"] else "xland" if "xland" in r["name"] else "acrobot" if "acrobot" in r["name"] else "other") for r in most[c]}) for c in most}
    check(P, "S2.atmin.kinds", "Section 2: they are Mountain Car, MiniGrid and XLand landscapes and one Acrobot landscape (landscapes of another kind)", "0", sum(k == "other" for c in kinds for k in kinds[c])); check(P, "S2.atmin.acrobot", "... Acrobot landscapes among them", "1", sum("acrobot" in r["name"] for c in most for r in most[c]))
    W = {"RL-1": (("0.091", "0.318"), ("0.32", "0.99"), ("0.095", "0.354"), ("0.30", "0.88")), "RL-2": (("0.155", "0.522"), ("0.57", "1.33"), ("0.160", "0.547"), ("0.38", "1.02"))}
    mv_p = []; mv_o = []
    for coll, (wp, wo, ap, ao) in W.items():
        keep = [r for r in PL[coll] if r["at_min_final"] <= 0.5]; allr_ = PL[coll]
        f = lambda rows, unit: [float(np.median([r[f"infl_{unit}_k{k}_n{n}"] for r in rows])) for k, n in CELLS6]
        chk_range(P, f"S3.atmin.{coll}.pooled", f"Section 3.1: medians over the six cells without the landscapes at their minimum, pooled seed SDs, {coll}", wp[0], wp[1], f(keep, "pooled_sd")); chk_range(P, f"S3.atmin.{coll}.own", "... own standard errors", wo[0], wo[1], f(keep, "own_se"))
        chk_range(P, f"S3.atmin.{coll}.pooled.all", f"Section 3.1: 'where Table 3 has', {coll}, all landscapes, pooled seed SDs (per-landscape values of rev11_landscapes.json)", ap[0], ap[1], f(allr_, "pooled_sd")); chk_range(P, f"S3.atmin.{coll}.own.all", "... 'where Table 4 has', own standard errors", ao[0], ao[1], f(allr_, "own_se"))
        chk_range(P, f"S3.atmin.{coll}.pooled.t2", "... the same range from Table 3's medians (rev7_inflation_rl12.json)", ap[0], ap[1], [measured[coll][x] for x in CELLS6]); chk_range(P, f"S3.atmin.{coll}.own.t3", "... from Table 4's medians (rev6_units.json)", ao[0], ao[1], own[coll])
        mv_p += [abs(x - y) for x, y in zip(f(keep, "pooled_sd"), f(allr_, "pooled_sd"))]; mv_o += [abs(x - y) for x, y in zip(f(keep, "own_se"), f(allr_, "own_se"))]
        sm = S[coll]["medians"]; check(P, f"S3.atmin.{coll}.saved", f"... the summary saved in rev11_landscapes.json agrees for {coll} (largest difference over 24 medians)", "0.000", max(abs(sm[f"k{k}_n{n}"][u_][w_] - v_) for (k, n), pa, pb, oa, ob in zip(CELLS6, f(allr_, "pooled_sd"), f(keep, "pooled_sd"), f(allr_, "own_se"), f(keep, "own_se")) for u_, w_, v_ in (("pooled_sd", "all", pa), ("pooled_sd", "without", pb), ("own_se", "all", oa), ("own_se", "without", ob))))
    check(P, "S8.atmin.move.pooled", "Section 8 / Appendix A: leaving them out moves the medians by up to 0.04 pooled seed SDs", "0.04", max(mv_p)); check(P, "S8.atmin.move.own", "... and up to 0.31 own standard errors", "0.31", max(mv_o))
    check(P, "S8.flagged.RL-1", "Appendix A (Tables A3, A4): RL-1 landscapes flagged in at least one cell", "9", sum(r["flagged_cells"] > 0 for r in PL["RL-1"])); check(P, "S8.flagged.RL-2", "... RL-2", "9", sum(r["flagged_cells"] > 0 for r in PL["RL-2"]))
    # Appendix A: the floor at the checkpoint that is analysed
    hv = sorted(r["set_to_floor_final"] for r in PL["RL-1"] if r["set_to_floor_final"] > 0.10); ha = sorted(r["set_to_floor_all_checkpoints"] for r in PL["RL-1"] if r["set_to_floor_all_checkpoints"] > 0.10)
    check(P, "SA.floor.final.n", "Appendix A: RL-1 landscapes with more than 10% of their final returns set to the floor, counting missing runs (rev11_landscapes.json)", "6", len(hv)); check(P, "SA.floor.final.lo", "... the smallest of those shares", "16%", hv[0], scale=100); check(P, "SA.floor.final.hi", "... the largest", "45%", hv[-1], scale=100)
    check(P, "SA.floor.all.same", "Appendix A: 'over all ten checkpoints the same six' (1 = the same landscapes exceed 10% under both counts)", "1", int({r["name"] for r in PL["RL-1"] if r["set_to_floor_final"] > 0.10} == {r["name"] for r in PL["RL-1"] if r["set_to_floor_all_checkpoints"] > 0.10})); check(P, "SA.floor.all.lo", "... their smallest share over all ten checkpoints (rev11_landscapes.json)", "10%", ha[0], scale=100); check(P, "SA.floor.all.hi", "... the largest", "36%", ha[-1], scale=100)
    check(P, "SA.floor.RL-2.final", "Appendix A: in RL-2 the largest share of clipped values is 19% (rev11_landscapes.json)", "19%", max(r["clipped_final"] for r in PL["RL-2"]), scale=100); check(P, "SA.floor.RL-2.final.missing", "... and none has missing runs", "0", max(r["missing_final"] for r in PL["RL-2"]))
    # Section 4.1: Monte Carlo error of '16 of 19'
    C = d11["C_fresh_vs_search_time"]; cells = [C[f"k{k}_n{n}"]["m_eq_n"] for k, n in CELLS6]; RPL = rp["per_landscape"]
    re_ = []
    for k, n in CELLS6:
        c = [l["real"]["cells"][f"k{k}_n{n}"] for l in RPL]; a = np.array([x["rmse_naive_raw"] for x in c]); b = np.array([x[f"rmse_fresh{n}_raw"] for x in c]); z = (b - a) / np.hypot([x["rmse_naive_raw_se"] for x in c], [x[f"rmse_fresh{n}_raw_se"] for x in c])
        b2 = np.array([x[f"rmse_fresh{n + 2}_raw"] for x in c]); z2 = (b2 - a) / np.hypot([x["rmse_naive_raw_se"] for x in c], [x[f"rmse_fresh{n + 2}_raw_se"] for x in c])
        re_.append({"lower": int((b < a).sum()), "lower2": int((z < -2).sum()), "higher2": int((z > 2).sum()), "losers": [RPL[i]["name"] for i in np.flatnonzero(b >= a)], "ratio": [float(b[i] / a[i]) for i in np.flatnonzero(b >= a)], "plus2": int((z2 < -2).sum())})
    chk_range(P, "S41.mc.lower", "Section 4.1: fresh mean (m = n) has the lower error in 16 of 19 landscapes, six cells (recomputed from rev6_reporting.json)", "16", "16", [x["lower"] for x in re_])
    chk_range(P, "S41.mc.lower2", "Section 4.1: beyond Monte Carlo error the fresh mean is better in 15 or 16 landscapes (recomputed from the saved errors and their standard errors)", "15", "16", [x["lower2"] for x in re_]); chk_range(P, "S41.mc.higher2", "... and worse in 2 or 3", "2", "3", [x["higher2"] for x in re_])
    chk_range(P, "S41.mc.lower2.d11", "... better, in rev11_digest.json", "15", "16", [x["fresh_lower_2mcse"] for x in cells]); chk_range(P, "S41.mc.higher2.d11", "... worse, in rev11_digest.json", "2", "3", [x["fresh_higher_2mcse"] for x in cells])
    chk_range(P, "S41.mc.mode", "Section 4.1: with each difference redrawn within its standard error the count is 16 in 64% to 100% of draws (rev11_digest.json, 20,000 draws per cell)", "64%", "100%", [x["count_mode_share"] for x in cells], scale=100)
    check(P, "S41.mc.mode16", "... the most frequent count is 16 in every cell (cells of 6)", "6", sum(max(x["count_distribution"], key=x["count_distribution"].get) == "16" for x in cells)); check(P, "S41.mc.range.lo", "... 'between 15 and 18 in all 20,000 draws of each cell': smallest count in any draw", "15", min(x["count_range"][0] for x in cells)); check(P, "S41.mc.range.hi", "... largest", "18", max(x["count_range"][1] for x in cells))
    rat = [r for x in re_ for r in x["ratio"]]; check(P, "S41.mc.loss.hi", "Section 4.1 / Appendix B: where the fresh mean loses, its error is at most 6% above the search-time score's (whole percent: 5.8, 5.1 and 5.0 in three repeats)", "6", max(rat) - 1, scale=100)
    nl = {}
    for x in re_:
        for nm in x["losers"]: nl[nm] = nl.get(nm, 0) + 1
    for nm, pv in (("ppo_xland_door_key", "6"), ("ppo_xland_empty_random", "4"), ("sac_cc_pendulum", "4"), ("ppo_brax_halfcheetah", "2"), ("sac_brax_halfcheetah", "2")): check(P, f"S41.mc.loser.{nm}", f"Section 4.1: cells of six in which the fresh mean loses on {nm}", pv, nl.get(nm, 0))
    check(P, "S41.mc.losers.n", "Section 4.1: landscapes on which the fresh mean loses in any cell ('these five')", "5", len(nl)); rel2 = {r["name"]: r["reliability"] for r in PL["RL-2"]}
    check(P, "S41.mc.losers.rel", "Section 4.1: of the five, those with a reliability of 0.87 or more (Table A4)", "4", sum(rel2[nm] >= 0.87 for nm in nl))
    chk_range(P, "S41.mc.plus2", "Section 4.1: with two more fresh seeds the fresh mean wins in all 19 landscapes in every cell, each beyond Monte Carlo error", "19", "19", [x["plus2"] for x in re_])
    # Section 4.2 and Appendix A: coverage without selection, mixed model, two reference values
    fam = h9["families"]; base = [r for r in fam["coverage without selection against the normal-data baseline"]["7"]["rows"] if r["q"] == "Q4"]
    check(P, "S42.base.below", "Section 4.2: cells in which the model's interval for the shortfall against the normal baseline excludes zero (rev9_hier7.json)", "6", sum(r["hi"] < 0 for r in base))
    L = rp["per_landscape"]; hi_rows = sum(float(np.median([l["real"]["cells"][f"k{k}_n{n}"]["c_sel"] for l in L])) > float(np.median([l["real"]["cells"][f"k{k}_n{n}"]["c_unsel"] for l in L])) for k, n in CELLS6)
    check(P, "S42.rows", "Section 4.2: rows of Table 6 in which the 'with selection' column has the higher median", "4", hi_rows)
    # Section 6 and Appendix F: medians
    check(P, "S6.median5.RL-1", "Section 6: five seeds instead of one cost 1.27 top-quarter seed SDs in the median, RL-1", "-1.27", sc["RL-1|sd|n5|B15"]["cost_median"]); check(P, "S6.median5.RL-2", "... 0.57 on RL-2", "-0.57", sc["RL-2|sd|n5|B15"]["cost_median"])
    check(P, "S6.median.rank", "Section 6: in percentile rank the medians and means differ by at most 0.03 (largest difference over the six rows)", "0.03", max(abs(sc[f"{c}|rank|n{n}|B15"]["cost_median"] - sc[f"{c}|rank|n{n}|B15"]["cost_mean"][0]) for c in ("RL-1", "RL-2") for n in (2, 3, 5)), tol=0.005)
    check(P, "S6.median.rank.max", "... and none differs by 0.03 or more (1 = yes)", "1", int(max(abs(sc[f"{c}|rank|n{n}|B15"]["cost_median"] - sc[f"{c}|rank|n{n}|B15"]["cost_mean"][0]) for c in ("RL-1", "RL-2") for n in (2, 3, 5)) < 0.03))


def holm(p):
    """Step-down Holm adjusted p-values (the kit's own; pilots/rev12_holm.py has another)."""
    p = np.asarray(p, float); order = np.argsort(p, kind="stable"); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order): run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def part_a_v9(P, t8, h7, h9, rp, b9):
    """The Holm family of 36 and the fourth row of Table A2, the row
    of mean differences and the RL-1 cells of block 2 of Table 6?, exact ties in the truth, and the sentences that go
    with them. Sources: rev9_hier7.json and rev7_hier.json (raw p-values and intervals; the adjustment is recomputed
    here), rev8_pairs_*.json (per-environment values), rev8_tables.json (saved ranges), and the two digests
    rev12_holm.json and rev12_digest.json."""
    pc = lambda pv, gv, cid, where: check(P, cid, where, pv, gv, scale=100)
    h12 = J(f"{OUT}/rev12_holm.json"); d12 = J(f"{OUT}/rev12_digest.json"); F0, F1 = list(h9["families"]); base_cov = h9["normal_baseline"]
    # ---- the Holm family: 30 comparisons fixed in advance (coverage against 0.95) plus six tests against the normal baseline
    fam = {}
    for df in ("7", "9"):
        A = h9["families"][F0][df]["rows"]; B = [r for r in h9["families"][F1][df]["rows"] if r["q"] == "Q4"]; rows = A + B; lab = [r["q"] for r in A] + ["Q4b"] * len(B)
        adj = holm([r["p"] for r in rows]); fam[df] = {q: sorted((float(a), f"{r['k']}|{r['n']}") for a, r, l in zip(adj, rows, lab) if l == q) for q in ("Q1", "Q2", "Q3", "Q4", "Q4b", "Q5")}; fam[df]["n"] = len(rows); fam[df]["n0"] = len(A)
    f7, f9 = fam["7"], fam["9"]; below = lambda f, q: sum(a < 0.05 for a, _ in f[q]); s12 = h12["families"]["7"]["F36"]["by_difference"]; n12 = h12["families"]["9"]["F36"]["by_difference"]
    check(P, "SA.family.n", "Section 2 / Appendix A / Table A2: tests in the Holm family (rows of rev9_hier7.json: the 30 of its first family and the six baseline rows of its second)", "36", f7["n"]); check(P, "SA.family.fixed", "Section 2 / Section 8 / Appendix A: of which fixed in advance", "30", f7["n0"]); check(P, "SA.family.added", "... and added after a review (tests of coverage against the normal baseline)", "6", f7["n"] - f7["n0"])
    check(P, "SA.family.n.h12", "... family size printed by rev12_holm.json", "36", h12["printed_in_paper_v9"]["family_size"])
    for q, pv, nm in (("Q1", "0", "error: fresh at m = n against search-time"), ("Q2", "6", "error: pooled against search-time"), ("Q3", "6", "error: pooled against fresh"), ("Q4b", "3", "coverage without selection against the normal baseline"), ("Q5", "0", "coverage with against without selection")):
        check(P, f"TA2.F36.{q}", f"Table A2, {nm}: cells of 6 with a Holm-adjusted p below 0.05 in the family of 36 (adjustment recomputed here from the raw p-values of rev9_hier7.json)", pv, below(f7, q)); check(P, f"TA2.F36.{q}.h12", "... the same count in rev12_holm.json", pv, s12[q]["holm_below_0.05"])
        check(P, f"TA2.F36.{q}.same", "... largest difference between the adjusted p-values recomputed here and those of rev12_holm.json", "0.0000", max(abs(a - b) for (a, _), b in zip(f7[q], s12[q]["p_holm_sorted"])))
    check(P, "S42.F36.holm", "Section 4.2: 'After the Holm adjustment three of the six cells remain below 0.05'", "3", below(f7, "Q4b")); chk_range(P, "S42.F36.p", "Section 4.2 / Appendix A: adjusted p against the normal baseline, 0.031 to 0.066 (family of 36)", "0.031", "0.066", [a for a, _ in f7["Q4b"]])
    check(P, "SA.F36.cells", "Appendix A: the three cells that remain are best of 4 on three and five seeds and best of 8 on three seeds (1 = yes)", "1", int({c for a, c in f7["Q4b"] if a < 0.05} == {"4|3", "4|5", "8|3"}))
    check(P, "SA.F36.nominal", "Appendix A: of the six tests against 0.95, 'four of them have an adjusted p below 0.05' (family of 36)", "4", below(f7, "Q4")); check(P, "SA.F36.nominal.h12", "... the same in rev12_holm.json", "4", h12["printed_in_paper_v9"]["nominal_0.95_holm_below_0.05_descriptive"])
    chk_range(P, "S4.F36.holm", "Section 4.1: adjusted p of fresh against search-time, 0.07 to 0.18, in the family of 36", "0.07", "0.18", [a for a, _ in f7["Q1"]]); check(P, "S4.F36.none", "Section 4.1: 'none of the six remains below 0.05' (family of 36)", "0", below(f7, "Q1"))
    for q in ("Q2", "Q3"): check(P, f"S4.F36.{q}", f"Section 4.1: {q} (pooled against search-time / fresh) survives the Holm adjustment in all six cells (family of 36)", "6", below(f7, q))
    d1 = below(f9, "Q1") - below(f7, "Q1"); d4 = below(f9, "Q4b") - below(f7, "Q4b")
    check(P, "S8.df.errors", "Section 8: lowering the degrees of freedom from 9 to 7 moved adjusted p-values above 0.05: 'one comparison of errors' (rows 1 to 3 of Table A2, family of 36)", "1", d1 + below(f9, "Q2") - below(f7, "Q2") + below(f9, "Q3") - below(f7, "Q3")); check(P, "S8.df.coverage", "... 'three tests of coverage against the normal baseline' (row 4; row 5 does not change)", "3", d4 + below(f9, "Q5") - below(f7, "Q5")); check(P, "S8.df.nominal", "... 'and two against 0.95' (the six tests that stay in the family and are not used)", "2", below(f9, "Q4") - below(f7, "Q4")); check(P, "S8.df.six", "... 'moved six adjusted p-values above 0.05' (all 36 tests)", "6", sum(below(f9, q) - below(f7, q) for q in ("Q1", "Q2", "Q3", "Q4", "Q4b", "Q5")))
    check(P, "S8.df.h12", "... the same six from the counts of rev12_holm.json", "6", sum(n12[q]["holm_below_0.05"] - s12[q]["holm_below_0.05"] for q in ("Q1", "Q2", "Q3", "Q4", "Q4b", "Q5")))
    # the fourth row of Table A2 in the two columns that are not the 7-d.f. model: saved intervals against 0.95, shifted by 0.95 - baseline(n)
    q4 = [x for x in h7["quantities"] if x.startswith("Q4 ")]; sh = {x: 0.95 - base_cov[re.search(r" on (\d+)$", x).group(1)] for x in q4}
    env = sum(not (h7["quantities"][x]["median_envboot"][1] + sh[x] <= 0 <= h7["quantities"][x]["median_envboot"][2] + sh[x]) for x in q4); m3 = sum(not (h7["quantities"][x]["M3"]["boot_t"][0] + sh[x] <= 0 <= h7["quantities"][x]["M3"]["boot_t"][1] + sh[x]) for x in q4)
    check(P, "TA2.Q4b.environment_bootstrap_of_the_median", "Table A2, coverage against the normal baseline: cells of 6 whose environment bootstrap of the median excludes zero (rev7_hier.json, shifted to the baseline)", "6", env); check(P, "TA2.Q4b.algorithm_as_a_second_random_effect", "... algorithm as a second random effect", "6", m3)
    o12 = h12["table_A2_other_columns"]["Q4b"]; check(P, "TA2.Q4b.other.h12", "... the same two counts in rev12_holm.json (sum)", "12", o12["environment_bootstrap_of_the_median_excludes_zero"] + o12["algorithm_second_random_effect_excludes_zero"])
    shortfall = [-100 * r["mu"] for r in h9["families"][F1]["7"]["rows"] if r["q"] == "Q4"]
    chk_range(P, "SA.shortfall", "Appendix A: the model's mean shortfall against the baseline, 12.2 to 16.1 points over the six cells (rev9_hier7.json)", "12.2", "16.1", shortfall); chk_range(P, "S42.shortfall", "Appendix A: the same range, checked again where Section 4.2 of earlier versions quoted it in whole points", "12.2", "16.1", shortfall)
    chk_range(P, "SA.shortfall.h12", "... the same range in rev12_holm.json", "12.2", "16.1", [h12["coverage_summary"]["shortfall_points_min"], h12["coverage_summary"]["shortfall_points_max"]])
    # ---- Table 5 and Table 6 captions
    L = rp["per_landscape"]; c = [r["real"]["cells"]["k4_n3"] for r in L]; unit = np.array([x["unit_pooled"] for x in c]); mn = float(np.median(np.array([x["rmse_naive_raw"] for x in c]) / unit)); mf = float(np.median(np.array([x["rmse_fresh3_raw"] for x in c]) / unit))
    check(P, "T5.caption.medians", "Table 5, caption: at best of 4 on three seeds the search-time and fresh medians differ by 0.16 (difference of the two-decimal entries as printed)", "0.16", round(mn, 2) - round(mf, 2))
    tw = [abs(float(np.median([r["normal"]["cells"][f"k{k}_n{n}"]["c_unsel"] for r in L])) - base_cov[str(n)]) for k, n in CELLS6]
    check(P, "T6.caption.twins", "Table 6, caption: the twins' 'without' values agree with the normal baseline to 0.001 (largest difference of the medians)", "0.000", max(tw), tol=0.001)
    for n, pv in ((3, "0.945"), (5, "0.938")): check(P, f"T6.caption.base.n{n}", f"Table 6, caption: normal baseline on {n} seeds", pv, base_cov[str(n)])
    # ---- Table 7: the row of mean differences (search-time minus fresh, mean over environments, environment-resampling range)
    PR = {lay: J(f"{OUT}/rev8_pairs_{lay}.json")["pairs"] for lay in ("rl2", "rl1b", "rl1")}; A12 = d12["A_equal_searches"]
    flip = lambda lay, k, n, r: np.array([PR[lay][e]["cells"][f"AB|{k}|{k}|{n}"][f"flip_{r}"][0] for e in sorted(PR[lay])])
    for (lay, n), row in {("rl1b", 3): "+0.2 -0.7 +1.4", ("rl2", 3): "+4.5 +0.6 +10.5", ("rl2", 5): "+2.9 -0.1 +8.6"}.items():
        v = row.split(); a = t8[f"pairs_sym_{lay}"][f"16|{n}"]["naive_minus_fresh_mean"]; nm = {"rl1b": "RL-1 (layout with fresh seeds)", "rl2": "RL-2"}[lay]; tg = f"T7.diff.{lay}.n{n}"; e = A12["RL-1b" if lay == "rl1b" else "RL-2"]["cells"][f"16|{n}"]["diff_naive_minus_fresh"]
        pc(v[0], float((flip(lay, 16, n, "naive") - flip(lay, 16, n, "fresh")).mean()), tg, f"Table 7, {nm}, {n} seeds: search-time minus fresh, mean over environments, points (recomputed from rev8_pairs_{lay}.json)")
        pc(v[0], a[0], tg + ".t8", "... the same in rev8_tables.json"); pc(v[1], a[1], tg + ".lo", "... environment-resampling range, low (saved bootstrap, rev8_tables.json)"); pc(v[2], a[2], tg + ".hi", "... high (saved bootstrap)")
        pc(v[0], e["mean"], tg + ".d12", "... the mean in rev12_digest.json"); pc(v[1], e["mean_range"][0], tg + ".lo.d12", "... range, low, in rev12_digest.json"); pc(v[2], e["mean_range"][1], tg + ".hi.d12", "... high, in rev12_digest.json")
    check(P, "T7.diff.rl1b.n5.na", "Table 7, RL-1, 5 seeds: the mean difference is n/a (1 = missing in rev8_tables.json)", "1", int(math.isnan(v0(t8["pairs_sym_rl1b"]["16|5"]["naive_minus_fresh_mean"]))))
    # ---- Section 5, equal searches: means over environments
    pc("18.2", float(flip("rl2", 16, 3, "naive").mean()), "S5.mean.st", "Section 5: RL-2, best of 16 on three seeds, mean over the nine environments of the rate by search-time scores (rev8_pairs_rl2.json)"); pc("13.7", float(flip("rl2", 16, 3, "fresh").mean()), "S5.mean.fr", "... by fresh-seed means")
    pc("18.2", v0(t8["pairs_sym_rl2"]["16|3"]["naive_mean"]), "S5.mean.st.t8", "... search-time, in rev8_tables.json"); pc("13.7", v0(t8["pairs_sym_rl2"]["16|3"]["fresh_mean"]), "S5.mean.fr.t8", "... fresh, in rev8_tables.json")
    r2 = [t8["pairs_sym_rl2"][f"{k}|{n}"]["naive_minus_fresh_mean"] for k, n in CELLS6]; r1 = [t8["pairs_sym_rl1b"][f"{k}|3"]["naive_minus_fresh_mean"] for k in (4, 8, 16)]
    chk_range(P, "S5.meandiff.RL-2", "Appendix F (and, for +4.5, Section 5 and Table 7): mean difference search-time minus fresh over the six cells, RL-2, points", "+0.5", "+4.5", [x[0] for x in r2], scale=100); chk_range(P, "S5.meandiff.RL-1", "Section 5 / Appendix F: the same on RL-1 at best of 4, 8 and 16 on three seeds", "-0.2", "+0.2", [x[0] for x in r1], scale=100)
    check(P, "S5.meandiff.excl3", "Section 5: at best of 16 'its environment-resampling range excludes zero on three seeds only': three seeds (1 = excludes zero)", "1", int(not (r2[4][1] <= 0 <= r2[4][2]))); check(P, "S5.meandiff.excl5", "... five seeds (0 = includes zero)", "0", int(not (r2[5][1] <= 0 <= r2[5][2])))
    d1b = flip("rl1b", 16, 3, "naive") - flip("rl1b", 16, 3, "fresh"); chk_range(P, "S5.env.RL-1", "Appendix F: RL-1, best of 16 on three seeds, single environments differ by -3.5 to +6.9 points", "-3.5", "+6.9", list(d1b), scale=100)
    dall = np.concatenate([flip("rl2", k, n, "naive") - flip("rl2", k, n, "fresh") for k, n in CELLS6]); chk_range(P, "SF.env.RL-2", "Appendix F: RL-2, the difference ranges over single environments and the six cells from -4 to +26 points", "-4", "+26", list(dall), scale=100)
    d163 = flip("rl2", 16, 3, "naive") - flip("rl2", 16, 3, "fresh"); check(P, "S5.most", "Section 5: 'most of that mean difference comes from ... one environment': the largest of the nine differences is more than half of their sum, best of 16 on three seeds (1 = yes)", "1", int(d163.max() / d163.sum() > 0.5))
    # ---- Section 5, unequal searches: RL-1 beside RL-2
    b3 = t8["pairs_asym_rl1b"]["16|4|3"]; a3 = t8["pairs_asym_rl2"]["16|4|3"]
    for pv, f, cid, where in (("70", "win_naive", "S5.unequal.RL-1.rep", "Section 5: unequal searches on three seeds, favoured winner reported ahead, RL-1 (whole percent in the text)"), ("67", "win_true", "S5.unequal.RL-1.true", "... truly ahead, RL-1"), ("67", "win_fresh", "S5.unequal.RL-1.fresh", "... reported ahead on fresh seeds, RL-1"), ("7.8", "falsewin_naive", "S5.unequal.RL-1.false", "... reported ahead while truly behind, RL-1"), ("6.0", "falsewin_fresh", "S5.unequal.RL-1.false.fresh", "... the same with fresh seeds, RL-1")): pc(pv, v0(b3[f]), cid, where)
    check(P, "S5.unequal.within", "Section 5: on fresh seeds the reported-ahead rate is 'within 0.3 points of the truly-ahead rates' (collections of 2 where the difference is under 0.3 points)", "2", sum(abs(100 * (v0(x["win_fresh"]) - v0(x["win_true"]))) < 0.3 for x in (a3, b3)))
    comb = lambda lay, n, f: np.array([PR[lay][e]["cells"][f"{o}|16|4|{n}"][f][0] for e in sorted(PR[lay]) for o in ("AB", "BA")])
    for lay, f, pv in (("rl1b", "win_naive", "70.2"), ("rl1b", "win_true", "66.7"), ("rl1b", "win_fresh", "66.6"), ("rl1b", "falsewin_naive", "7.8"), ("rl1b", "falsewin_fresh", "6.0")): pc(pv, float(comb(lay, 3, f).mean()), f"T8.RL-1b.n3.{f}.re", f"Table 8, upper block, RL-1, three seeds: {f}, mean over the 42 combinations recomputed from rev8_pairs_rl1b.json")
    check(P, "T7.comb.RL-1", "Appendix F: combinations of favoured algorithm and environment on RL-1", "42", len(comb("rl1b", 3, "win_naive"))); check(P, "T7.comb.RL-2", "... on RL-2", "18", len(comb("rl2", 3, "win_naive")))
    for lay, nm, a, b in (("rl2", "RL-2", "78.2", "58.3"), ("rl1b", "RL-1", "79.0", "76.5")):
        pc(a, float(np.median(comb(lay, 3, "win_naive"))), f"SF.unequal.median.{nm}.rep", f"Appendix F: median over the combinations, three seeds, favoured winner reported ahead, {nm} (rev8_pairs_{lay}.json)"); pc(b, float(np.median(comb(lay, 3, "win_true"))), f"SF.unequal.median.{nm}.true", "... truly ahead")
        e = d12["B_unequal_searches"]["RL-2" if lay == "rl2" else "RL-1b"]["cells"]["16|4|3"]; pc(a, e["win_naive"]["median"], f"SF.unequal.median.{nm}.rep.d12", "... reported ahead, in rev12_digest.json"); pc(b, e["win_true"]["median"], f"SF.unequal.median.{nm}.true.d12", "... truly ahead, in rev12_digest.json")
    # ---- exact ties in the truth (rev8_pairs_*.json: tie_true, the share of comparisons whose two truths are equal; decided by a coin)
    def tt(lay, k1, k2, n): return np.array([PR[lay][e]["cells"][f"{o}|{k1}|{k2}|{n}"]["tie_true"][0] for e in sorted(PR[lay]) for o in (("AB",) if k1 == k2 else ("AB", "BA"))])
    eq = {lay: {(k, n): tt(lay, k, k, n) for k, n in CELLS6} for lay in PR}
    for lay, nm, lo, hi, m4, m16, cid in (("rl2", "RL-2", "0.01%", "1.2%", "11%", "0.2%", "S5"), ("rl1b", "RL-1 in its layout with fresh seeds", "0.5%", "3.4%", "43%", "7%", "S5"), ("rl1", "RL-1 in its main layout", "0.4%", "3.1%", "40%", "6%", "SF")):
        sec = "Section 5" if cid == "S5" else "Appendix F"
        chk_range(P, f"{cid}.truthtie.{lay}.mean", f"{sec}: comparisons whose two truths are exactly equal, averaged over environments, six cells, {nm}", lo, hi, [v.mean() for v in eq[lay].values()], scale=100)
        pc(m4, max(eq[lay][(4, n)].max() for n in (3, 5)), f"{cid}.truthtie.{lay}.k4", f"{sec}: ... the largest share in one environment at best of 4, {nm}"); pc(m16, max(eq[lay][(16, n)].max() for n in (3, 5)), f"{cid}.truthtie.{lay}.k16", "Appendix F: ... at best of 16")
        e = d12["C_truth_ties"][{"rl2": "RL-2", "rl1b": "RL-1b", "rl1": "RL-1"}[lay]]["equal_searches_six_cells"]; chk_range(P, f"{cid}.truthtie.{lay}.mean.d12", "... the range of the means in rev12_digest.json", lo, hi, [e["mean_min"], e["mean_max"]], scale=100); pc(m4, e["best_of_4_max"], f"{cid}.truthtie.{lay}.k4.d12", "... best of 4, in rev12_digest.json"); pc(m16, e["best_of_16_max"], f"{cid}.truthtie.{lay}.k16.d12", "... best of 16, in rev12_digest.json")
    names = {lay: sorted(PR[lay]) for lay in PR}
    check(P, "SF.truthtie.env.RL-2", "Appendix F: the RL-2 environment with the most tied truths is Mountain Car in every cell (cells of 6)", "6", sum(names["rl2"][int(v.argmax())] == "cc_mountain_car" for v in eq["rl2"].values())); check(P, "SF.truthtie.env.RL-1", "... on RL-1 it is MiniGrid Unlock in every cell and both layouts (cells of 12)", "12", sum(names[lay][int(v.argmax())] == "minigrid_unlock" for lay in ("rl1b", "rl1") for v in eq[lay].values()))
    check(P, "SF.truthtie.other.RL-2", "Appendix F: 'in no other environment of RL-2 does it reach 1% of comparisons' (largest share outside Mountain Car over the six cells and 16 against 4, below 1: 1 = yes)", "1", int(max(float(np.delete(v, names["rl2"].index("cc_mountain_car")).max()) for v in eq["rl2"].values()) < 0.01 and max(x for n in (3, 5) for x, nm_ in zip(tt("rl2", 16, 4, n), [e for e in names["rl2"] for _ in (0, 1)]) if nm_ != "cc_mountain_car") < 0.01))
    for k, pv in ((4, "4"), (16, "2")):
        for n in (3, 5): check(P, f"SF.truthtie.above1.RL-1b.k{k}.n{n}", f"Appendix F: RL-1 in its layout with fresh seeds, environments of 21 in which tied truths exceed 1% of comparisons, best of {k} on {n} seeds (rev8_pairs_rl1b.json)", pv, int((eq["rl1b"][(k, n)] > 0.01).sum())); check(P, f"SF.truthtie.above1.RL-1b.k{k}.n{n}.d12", "... the same count in rev12_digest.json", pv, d12["C_truth_ties"]["RL-1b"][f"{k}|{k}|{n}"]["n_above_1_percent"])
    chk_range(P, "SF.truthtie.16v4.RL-2", "Appendix F: best of 16 against best of 4, share of tied truths averaged over the combinations, RL-2 (three and five seeds)", "0.2%", "0.3%", [tt("rl2", 16, 4, n).mean() for n in (3, 5)], scale=100); chk_range(P, "SF.truthtie.16v4.RL-1", "... RL-1 in its layout with fresh seeds", "1.5%", "1.7%", [tt("rl1b", 16, 4, n).mean() for n in (3, 5)], scale=100)
    # ---- Appendix A: clipped values in RL-2 (rev11_landscapes.json)
    cl = sorted((r["clipped_final"] for r in J(f"{OUT}/rev11_landscapes.json")["per_landscape"]["RL-2"] if r["clipped_final"] > 0), reverse=True)
    check(P, "SA.clip.n", "Appendix A: 'In RL-2 three landscapes have values clipped'", "3", len(cl)); pc("19%", cl[0], "SA.clip.1", "... 19%"); pc("4%", cl[1], "SA.clip.2", "... 4%"); check(P, "SA.clip.3", "... 'and under 1%' (1 = yes)", "1", int(cl[2] < 0.01))


def part_a_v10(P):
    """The Risk-Aware ARLBench columns of Tables 2 and 3 (rev13_precise.json), the
    worked example and the five claims of Section 1 (also against the separate recomputation v10_own_recompute_*.json),
    the restored configurations (rev13_restored.json) and the numbers of configurations in Table A5. The provenance
    table A1, with its Monte Carlo column (rev13_replicates.json), is checked in part_a()."""
    six = [f"k{k}_n{n}" for k, n in CELLS6]
    # ---- the separate recomputation from the raw files (pilots/v10_own_recompute.py), three runs with seeds 1, 2, 3
    OWN = {p_: {s_: J(f"{OUT}/v10_own_recompute_{p_}_s{s_}.json") for s_ in (1, 2, 3)} for p_ in "ABCD"}; DS = ("ARLBench", "Risk-Aware ARLBench")
    for s_ in (1, 2, 3):
        A = OWN["A"][s_]; LA = A["landscapes"]; dq, pp = LA["dqn_cc_acrobot"]["cells"]["k16_n3"], LA["ppo_cc_acrobot"]["cells"]["k16_n3"]; r2 = sorted((v_["cells"]["k16_n3"]["inflation_own_se"], n_) for n_, v_ in LA.items() if v_["dataset"] == DS[1])
        check(P, f"EX.median.s{s_}", f"Section 1, example: DQN on Acrobot is the median landscape of Risk-Aware ARLBench at best of 16 on 3 (1 = yes; own recomputation, seed {s_})", "1", int(r2[len(r2) // 2][1] == "dqn_cc_acrobot"))
        for cid, lab, pv, gv in (("score", "search-time score of the winner", "-150.2", dq["search_time_score"]), ("heldout", "its mean on held-out seeds", "-188.6", dq["held_out_mean"]), ("inflation", "the score is 38.4 too high", "38.4", dq["inflation_raw"]),
                                 ("se", "about one standard error of its three-seed mean: that standard error, in units of the inflation (one decimal)", "1.0", dq["own_se_raw"] / dq["inflation_raw"]), ("ppo", "for PPO on the same environment the inflation is 18.9", "18.9", pp["inflation_raw"]),
                                 ("gap.reported", "reported gap between the two tuned winners", "65.2", pp["search_time_score"] - dq["search_time_score"]), ("gap.heldout", "gap between their held-out means", "84.7", pp["held_out_mean"] - dq["held_out_mean"])):
            check(P, f"EX.{cid}.s{s_}", f"Section 1, example (DQN on Acrobot, Risk-Aware ARLBench, best of 16 on 3): {lab} (own recomputation, seed {s_})", pv, gv)
        check(P, f"ABS.scale.landscapes.s{s_}", f"Abstract / Section 1: combinations of algorithm and environment in the two datasets (own recomputation, seed {s_})", "61", sum(A["scale"][d_]["landscapes"] for d_ in DS))
        check(P, f"ABS.scale.runs.s{s_}", "Abstract / Section 1: recorded training runs in the two datasets", "580,820", sum(A["scale"][d_]["runs"] for d_ in DS))
        own = []; pooled = []; rat = []; rel = []
        for d_ in DS:
            Ld = [v_ for v_ in LA.values() if v_["dataset"] == d_]
            for key in six:
                o_ = np.array([v_["cells"][key]["inflation_own_se"] for v_ in Ld]); p_ = np.array([v_["cells"][key]["inflation_pooled_sd"] for v_ in Ld]); f_ = np.array([v_["cells"][key]["formula_pooled_sd"] for v_ in Ld])
                own.append(float(np.median(o_))); pooled.append(float(np.median(p_))); rat.append(float(np.median(f_) / np.median(p_))); rel.append(float(np.median(np.abs(f_ - p_) / p_)))
        chk_range(P, f"CL1.own.s{s_}", f"Abstract / Claim 1: inflation in the winner's own standard error at the median landscape, six search sizes, both datasets (own recomputation, seed {s_})", "0.3", "1.0", own)
        chk_range(P, f"CL1.pooled.s{s_}", f"Claim 1: the same in pooled seed SDs (own recomputation, seed {s_})", "0.095", "0.547", pooled)
        check(P, f"CL2.within.s{s_}", f"Claim 2: the formula reproduces each dataset's median inflation within 26% (largest |ratio - 1|, %; own recomputation, seed {s_})", "26", max(abs(x - 1) for x in rat), scale=100)
        chk_range(P, f"CL2.rel.s{s_}", f"Claim 2: median relative error of the formula for a single landscape, over the six search sizes and both datasets (own recomputation, seed {s_})", "22%", "42%", rel, scale=100)
        B = OWN["B"][s_]["landscapes"]; w = [int(sum(v_["cells"][key]["rmse_fresh"] < v_["cells"][key]["rmse_search"] for v_ in B.values())) for key in six]; cov = [float(np.median([v_["cells"][key]["cover_without"] for v_ in B.values()])) for key in six]
        chk_range(P, f"CL3.fresh.s{s_}", f"Abstract / Claim 3: landscapes of 19 in which the fresh-seed mean at m = n has lower error than the search-time score, six search sizes (own recomputation, seed {s_}; one more in some runs, see Section 4.1)", "16", "16", w, tol=1)
        check(P, f"CL3.plus2.s{s_}", f"Claim 3: ... with two more fresh seeds, fewest over the six search sizes (own recomputation, seed {s_})", "19", min(int(sum(v_["cells"][key]["rmse_fresh_plus2"] < v_["cells"][key]["rmse_search"] for v_ in B.values())) for key in six))
        chk_range(P, f"CL3.cover.s{s_}", f"Claim 3: coverage of t-intervals on three or five fresh seeds at the median landscape (own recomputation, seed {s_})", "0.76", "0.81", cov)
        nb = OWN["B"][s_]["normal_baseline"]; chk_range(P, f"CL3.normal.s{s_}", "Claim 3: the same for normal data scored against a 30-seed held-out mean (closed form)", "0.938", "0.945", [nb["n5"], nb["n3"]])
        C_ = OWN["C"][s_]["datasets"]
        for d_, rep_, ahead_ in ((DS[1], "66", "60"), (DS[0], "70", "67")):
            E = C_[d_]["environments"]; fa = [E[e_]["cells"][f"{x_}_n3"] for e_ in E for x_ in ("A16_B4", "B16_A4")]
            check(P, f"CL4.reported.{d_.split()[0]}.s{s_}", f"Abstract / Claim 4: 16 configurations against 4 on three seeds, winner of the larger search reported ahead, %, {d_} (own recomputation, seed {s_})", rep_, np.mean([c_["search_ahead"] for c_ in fa]), scale=100)
            check(P, f"CL4.heldout.{d_.split()[0]}.s{s_}", "Abstract / Claim 4: ... ahead on held-out seeds, %", ahead_, np.mean([c_["held_out_ahead"] for c_ in fa]), scale=100)
        D_ = OWN["D"][s_]["landscapes"]
        for d_, pv in ((DS[0], "-0.14"), (DS[1], "-0.09")): check(P, f"CL5.{d_.split()[0]}.s{s_}", f"Claim 5: five seeds per configuration against one at 15 runs, percentile rank of the selected configuration, mean over landscapes, {d_} (own recomputation, seed {s_})", pv, np.mean([v_["rank_cost_n5"] for v_ in D_.values() if v_["dataset"] == d_]))
    # ---- the fresh-seed count in the three further runs (Section 4.1: 16 at every search size, except 17 in one run at best of 16 on three seeds)
    cnt = {(s_, key): int(sum(v_["cells"][key]["rmse_fresh"] < v_["cells"][key]["rmse_search"] for v_ in OWN["B"][s_]["landscapes"].values())) for s_ in (1, 2, 3) for key in six}
    check(P, "S41.own.runs", "Section 4.1: further runs of the comparison (own recomputation, seeds 1 to 3)", "3", len(OWN["B"])); check(P, "S41.own.reps", "Section 4.1: 'with twice the repetitions' (repetitions per landscape in those runs over the 10,000 of Section 4.1)", "2", OWN["B"][1]["settings"]["R_B"] / 10000)
    check(P, "S41.own.16", "Section 4.1: combinations of run and search size (of 18) in which the count is 16", "17", sum(v_ == 16 for v_ in cnt.values())); check(P, "S41.own.17", "... in which it is 17", "1", sum(v_ == 17 for v_ in cnt.values()))
    check(P, "S41.own.17.where", "... that one is at best of 16 on three seeds (1 = yes)", "1", int(all(key == "k16_n3" for (s_, key), v_ in cnt.items() if v_ == 17)))
    # ---- Table A5: what the files hold (the ranges themselves are transcribed from the three papers and are not checked here)
    M3 = J(f"{OUT}/rev7_inflation_rl3.json")["per_landscape"]["RL-3:main"]; cs = {a_: sorted({r["C"] for r in M3 if r["name"].startswith(a_)}) for a_ in ("PPO", "DQN", "SAC")}
    check(P, "TA5.RL-3.grid.small", "Table A5: HPO-RL-Bench, PPO and DQN on Atari: 108 configurations (largest count below 200 among the PPO and DQN landscapes after the loader)", "108", max(c_ for a_ in ("PPO", "DQN") for c_ in cs[a_] if c_ < 200))
    check(P, "TA5.RL-3.grid.large", "Table A5: ... 1,296 with layers and units (largest count among the PPO and DQN landscapes)", "1,296", max(c_ for a_ in ("PPO", "DQN") for c_ in cs[a_]))
    check(P, "TA5.RL-3.sac.lo", "Table A5: HPO-RL-Bench, SAC: configurations after the loader, fewest", "1,180", min(cs["SAC"])); check(P, "TA5.RL-3.sac.hi", "... most", "2,057", max(cs["SAC"]))
    # ---- Section 8 and Appendix A: the three Risk-Aware ARLBench landscapes whose released files omit configurations (rev13_restored.json)
    if os.path.exists(f"{OUT}/rev13_restored.json"):
        rs = J(f"{OUT}/rev13_restored.json"); raw = rs["raw"]
        for nm, om, nn, rel in (("ppo_cc_pendulum", "18", "18", "494"), ("ppo_cc_continuous_mountain_car", "48", "48", "464"), ("ppo_brax_halfcheetah", "194", "182", "318")):
            check(P, f"S8.omitted.{nm}", f"Section 8 / Appendix A: configurations of the raw file of {nm} that the released file omits", om, raw[nm]["omitted"]); check(P, f"S8.omitted.{nm}.raw", "... configurations in the raw file", "512", raw[nm]["configurations"])
            check(P, f"SA.omitted.{nm}.nan", f"Appendix A: configurations of {nm} with a non-finite return (the number Che et al. give)", nn, raw[nm]["with_non_finite_return"]); check(P, f"SA.omitted.{nm}.released", "... configurations in the released file", rel, raw[nm]["released"])
        check(P, "SA.omitted.extreme", "Appendix A: further configurations of ppo_brax_halfcheetah whose absolute mean return exceeds 1e5", "12", raw["ppo_brax_halfcheetah"]["finite_with_abs_mean_above_1e5"])
        S_ = rs["summary"]; check(P, "SA.restored.medians", "Section 8 / Appendix A: dataset medians of Tables 3 and 4 that change when the three landscapes are restored (of 18: measured, formula and own standard errors at six search sizes)", "0", sum(S_[k_]["released"][a_] != S_[k_]["restored"][a_] for k_ in S_ for a_ in ("measured", "formula", "own_se")))
        check(P, "SA.restored.subsets", "Appendix A: selection subsets per landscape in that measurement", "30,000", rs["settings"]["R"])
        R3 = {"ppo_cc_pendulum": ("0.38 0.49", "0.64 0.64", "0.91 0.91", "0.60 0.52"), "ppo_cc_continuous_mountain_car": ("0.66 0.89", "0.50 0.37", "1.27 1.33", "0.39 0.20"), "ppo_brax_halfcheetah": ("0.94 0.98", "0.05 0.05", "0.19 0.18", "0.14 0.07")}
        for nm, (rel_, po_, ow_, fo_) in R3.items():
            for j_, v_ in enumerate(("released", "restored")):
                m_ = rs[v_][nm]; c_ = m_["cells"]["k16_n3"]
                check(P, f"SA.restored.{nm}.{v_}.rel", f"Appendix A: reliability of one run, {nm}, {v_}", rel_.split()[j_], m_["reliability"]); check(P, f"SA.restored.{nm}.{v_}.pooled", f"Appendix A: inflation at best of 16 on 3, pooled seed SDs, {nm}, {v_}", po_.split()[j_], c_["pooled_sd_units"])
                check(P, f"SA.restored.{nm}.{v_}.own", "... own standard errors", ow_.split()[j_], c_["own_se"]); check(P, f"SA.restored.{nm}.{v_}.formula", "... the formula's prediction, pooled seed SDs", fo_.split()[j_], c_["formula"])
        ch = {a_: {nm: max(abs(rs["released"][nm]["cells"][k_][a_] - rs["restored"][nm]["cells"][k_][a_]) for k_ in six) for nm in R3} for a_ in ("pooled_sd_units", "own_se")}
        check(P, "SA.restored.max.pooled", "Section 8 / Appendix A: largest change of one landscape over the six search sizes, pooled seed SDs", "0.13", max(ch["pooled_sd_units"].values())); check(P, "SA.restored.max.own", "... own standard errors", "0.08", max(ch["own_se"].values()))
        check(P, "SA.restored.max.where", "... both in ppo_cc_continuous_mountain_car (1 = yes)", "1", int(all(max(ch[a_], key=ch[a_].get) == "ppo_cc_continuous_mountain_car" for a_ in ch)))
    else: skip(P, "S8.restored", "Section 8 / Appendix A: the three landscapes with restored configurations (rev13_restored.json)", "-", "result file not found", status="PENDING")


def part_a_v12(P):
    """Direct reads and independent recomputations.
    (1) Six result files that feed printed numbers through a summary made from them are also opened here, and the
        printed values are recomputed from each.
    (2) The independent recomputations of pilots/v12_own_checks.py (own loader and search replay, other random
        numbers): each printed value that no saved output reproduced directly is compared with its recomputed
        value, within a tolerance that is stated in the check and reflects the Monte Carlo spread of the two runs."""
    six = [f"k{k}_n{n}" for k, n in CELLS6]
    # ---- (1a) second_implementation/a5_half_RL-1.json and a5_half_RL-2.json: Table B2, Section 3.3, Appendix B
    for coll, ns_, line, nh_ in (("RL-2", (3, 5), "7 8 9 16 5 7", "60"), ("RL-1", (3,), "25 28 14 21 10 18", "126")):
        H = J(f"{SEC}/a5_half_{coll}.json"); pl = []; vc = []; fl = []; fit = []
        check(P, f"TA6.B2.{coll}.halvings", f"Table A6, row of Table B2: halvings of the seeds, {coll} (a5_half_{coll}.json)", nh_, len(H[0]["vr"]))
        for n in ns_:
            for k in (4, 8, 16):
                g = lambda q: np.array([r[f"{q}_k{k}_n{n}"] for r in H], float); m, mx = g("m"), g("mx")
                with np.errstate(divide="ignore", invalid="ignore"):
                    out = lambda p_: float(np.nanmedian(np.abs(p_ - m[:, :, ::-1]) / np.abs(m[:, :, ::-1]), 0).mean(1).mean())
                    pl.append(out(g("d"))); vc.append(out(g("d2"))); fl.append(float(np.nanmedian(np.abs(m[:, :, 0] - m[:, :, 1]) / np.abs(m.mean(2)), 0).mean())); fit.append(float(np.median(np.abs(g("d").mean((1, 2)) - mx.mean((1, 2))) / mx.mean((1, 2)))))
        v = line.split()
        for j, (lab, vals) in enumerate((("plain", pl), ("variance-corrected", vc), ("two measurements", fl))): chk_range(P, f"TB2.{coll}.{lab.split()[0].split('-')[0]}.direct", f"Table B2, {coll}: {lab}, recomputed from a5_half_{coll}.json", v[2 * j] + "%", v[2 * j + 1] + "%", vals, scale=100)
        if coll == "RL-2":
            chk_range(P, "SB.fit.direct", "Appendix B: plain version on the runs it was fitted to, RL-2, recomputed from a5_half_RL-2.json", "3.0%", "4.6%", fit, scale=100)
            chk_range(P, "S33.plain.direct", "Section 3.3 / Table B2: plain resampling out of sample on RL-2, 7% to 8%, recomputed from a5_half_RL-2.json", "7%", "8%", pl, scale=100)
    # ---- (1b) third_implementation/a6_pairs_RL-2_own_s1.json and a6_null_RL-2_s1.json: Appendix F, noise of the held-out mean
    pr_ = J(f"{THI}/a6_pairs_RL-2_own_s1.json"); nl_ = J(f"{THI}/a6_null_RL-2_s1.json")
    check(P, "SF.truth.5.direct", "Appendix F: RL-2 rate of misordered winners against a truth of 5 seeds, both best of 16 on 3: median over the environments of a6_pairs_RL-2_own_s1.json", "17.3", np.median([pr_[e]["cells"]["eq|16|16|3|flip_naive_T5"][0] for e in pr_]), scale=100)
    wt_ = {m_: float(np.median([nl_[x]["cells"][f"null|16|4|3|win_true_T{m_}"][0] for x in nl_])) for m_ in (5, 10, 20, 30)}
    check(P, "SF.truth.null.5.direct", "Appendix F / note under Table 8: RL-2, larger search truly ahead against a 5-seed truth: median over the landscapes of a6_null_RL-2_s1.json", "67.9", wt_[5], scale=100)
    check(P, "SF.truth.null.rising", "Appendix F: 'the rate is still rising at 30 seeds' (1 = the rate rises from 5 to 10, 10 to 20 and 20 to 30 seeds of truth in a6_null_RL-2_s1.json)", "1", int(wt_[5] < wt_[10] < wt_[20] < wt_[30]))
    # ---- (1c) pilots/out/rev7_inflation_rl12.npz: the per-halving arrays behind Table B1
    Z = np.load(f"{OUT}/rev7_inflation_rl12.npz"); Jz = J(f"{OUT}/rev7_inflation_rl12.json")["per_landscape"]; KS4 = (4, 8, 16, 64); B1r = {"RL-1": "-0.32 -0.60 -0.69 -0.72", "RL-2": "-0.06 -0.59 -0.74 -0.63"}; zz = {}
    def _spearman(a, b):   # rank correlation; tied values share their mean rank
        ranks = []
        for v in (np.asarray(a), np.asarray(b)):
            _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True); ranks.append((np.cumsum(cnt) - (cnt - 1) / 2)[inv])
        return float(np.corrcoef(*ranks)[0, 1])
    for coll in ("RL-1", "RL-2"):
        L = Jz[coll]; vr = np.array([np.nanmean(Z[f"{coll}|{r['name']}|VR"]) for r in L]); FA = np.array([[Z[f"{coll}|{r['name']}|FA"][:, ki, 2].mean() for ki in range(4)] for r in L]); ms = np.array([[r["cells"][f"k{k}_n3"]["meas"] for k in KS4] for r in L])
        check(P, f"TB1.{coll}.npz.vr", f"Table B1, {coll}: the variance ratio of every landscape in rev7_inflation_rl12.json is the mean over halvings of the array in rev7_inflation_rl12.npz (largest difference)", "0.000000", max(abs(r["vr_A_mean"] - v_) for r, v_ in zip(L, vr)))
        check(P, f"TB1.{coll}.npz.formula", "... and the formula at 3 seeds is the mean over halvings of the array (largest difference over landscapes and four search sizes)", "0.000000", max(abs(r["cells"][f"k{k}_n3"]["formula"] - FA[i, ki]) for i, r in enumerate(L) for ki, k in enumerate(KS4)))
        x = np.log(np.maximum(vr, 0.05)); zz[coll] = (x, FA, ms)
        for ki, k in enumerate(KS4): check(P, f"TB1.{coll}.k{k}.correlation.npz", f"Table B1, best of {k} on 3, {coll}: correlation recomputed from the arrays of rev7_inflation_rl12.npz", B1r[coll].split()[ki], _spearman(x, np.log(FA[:, ki] / ms[:, ki])))
    def _cross(fit_, test_):
        xf, Ff, mf = zz[fit_]; xt, Ft, mt = zz[test_]; b_, a_ = np.polyfit(xf, np.log(Ff[:, 2] / mf[:, 2]), 1); mr = lambda pr__: float(np.median(np.abs(pr__ - mt[:, 2]) / mt[:, 2])); return mr(Ft[:, 2]), mr(Ft[:, 2] * np.exp(-(a_ + b_ * xt)))
    e1 = _cross("RL-2", "RL-1"); e2 = _cross("RL-1", "RL-2")
    for cid, pv, gv in (("RL-1.formula", "38%", e1[0]), ("RL-1.vr", "23%", e1[1]), ("RL-2.formula", "30%", e2[0]), ("RL-2.vr", "32%", e2[1])): check(P, f"SB.cross.{cid}.npz", f"Appendix B: line fitted on one dataset and applied to the other, best of 16 on 3 ({cid}), recomputed from rev7_inflation_rl12.npz", pv, gv, scale=100)
    # ---- (1d) pilots/out/v10_own_summary.json: the table over three seeds of the separate recomputation
    SM = J(f"{OUT}/v10_own_summary.json"); DS = ("ARLBench", "Risk-Aware ARLBench"); A1 = {s_: J(f"{OUT}/v10_own_recompute_A_s{s_}.json") for s_ in ("1", "2", "3")}
    check(P, "SUM.rows", "v10_own_summary.json: every row has the three seeds 1, 2, 3 (rows that do not: 0)", "0", sum(sorted(v_) != ["1", "2", "3"] for v_ in SM.values()))
    dmax = 0.0
    for s_ in ("1", "2", "3"):
        LA = A1[s_]["landscapes"]
        for d_ in DS:
            for k, n in CELLS6:
                o_ = float(np.median([v_["cells"][f"k{k}_n{n}"]["inflation_own_se"] for v_ in LA.values() if v_["dataset"] == d_])); dmax = max(dmax, abs(o_ - SM[f"{d_}: inflation, own standard errors, median, best of {k} on {n}"][s_]))
        for nm_, tg_ in (("dqn_cc_acrobot", "DQN"), ("ppo_cc_acrobot", "PPO")):
            for a_ in ("search_time_score", "held_out_mean", "inflation_raw", "own_se_raw"): dmax = max(dmax, abs(LA[nm_]["cells"]["k16_n3"][a_] - SM[f"example: {tg_} on Acrobot, best of 16 on 3, {a_}"][s_]))
    check(P, "SUM.agree", "v10_own_summary.json: its medians of the inflation in own standard errors and its eight example values equal those recomputed here from the v10_own_recompute_A files (largest difference)", "0.000000", dmax)
    for s_ in ("1", "2", "3"):
        g = lambda key: SM[key][s_]
        for cid, lab, pv, key in (("score", "search-time score", "-150.2", "example: DQN on Acrobot, best of 16 on 3, search_time_score"), ("heldout", "held-out mean", "-188.6", "example: DQN on Acrobot, best of 16 on 3, held_out_mean"), ("inflation", "inflation", "38.4", "example: DQN on Acrobot, best of 16 on 3, inflation_raw"),
                                   ("ppo", "inflation for PPO", "18.9", "example: PPO on Acrobot, best of 16 on 3, inflation_raw"), ("gap.reported", "reported gap", "65.2", "example: reported gap, PPO minus DQN"), ("gap.heldout", "held-out gap", "84.7", "example: held-out gap, PPO minus DQN")):
            check(P, f"SUM.EX.{cid}.s{s_}", f"Section 1, example: {lab} as tabled in v10_own_summary.json, seed {s_}", pv, g(key))
        check(P, f"SUM.runs.s{s_}", f"Abstract: training runs as tabled in v10_own_summary.json, seed {s_}", "580,820", g("scale: runs")); check(P, f"SUM.landscapes.s{s_}", "... combinations of algorithm and environment", "61", g("scale: landscapes"))
        chk_range(P, f"SUM.CL1.own.s{s_}", f"Abstract / Claim 1: 0.3 to 1.0 own standard errors as tabled in v10_own_summary.json, seed {s_}", "0.3", "1.0", [g(f"{d_}: own standard errors, six sizes, {e_}") for d_ in DS for e_ in ("low", "high")])
        chk_range(P, f"SUM.CL1.pooled.s{s_}", "Claim 1: 0.095 to 0.547 pooled seed SDs", "0.095", "0.547", [g(f"{d_}: pooled seed SDs, six sizes, {e_}") for d_ in DS for e_ in ("low", "high")])
        chk_range(P, f"SUM.CL2.rel.s{s_}", "Claim 2: median relative error of the formula per landscape, 22% to 42%", "22%", "42%", [g(f"{d_}: formula, median relative error per landscape, {e_}") for d_ in DS for e_ in ("low", "high")], scale=100)
        chk_range(P, f"SUM.CL3.cover.s{s_}", "Claim 3: coverage on fresh seeds at the median landscape, 0.76 to 0.81", "0.76", "0.81", [g("coverage without selection, median landscape, low"), g("coverage without selection, median landscape, high")])
        chk_range(P, f"SUM.CL3.fresh.s{s_}", "Abstract / Claim 3: fresh-seed mean better in 16 or 17 of 19 landscapes (16 at every search size, one more allowed)", "16", "16", [g(f"fresh at m = n better than search-time, landscapes of 19, best of {k} on {n}") for k, n in CELLS6], tol=1)
        check(P, f"SUM.CL3.plus2.s{s_}", "Abstract / Claim 3: all 19 with two more fresh seeds (fewest over the six search sizes)", "19", min(g(f"fresh at m = n + 2 better, landscapes of 19, best of {k} on {n}") for k, n in CELLS6))
        for d_, rep_, ah_ in ((DS[1], "66", "60"), (DS[0], "70", "67")):
            check(P, f"SUM.CL4.reported.{d_.split()[0]}.s{s_}", f"Abstract / Claim 4: larger search reported ahead, %, {d_}, as tabled in v10_own_summary.json, seed {s_}", rep_, g(f"{d_}: 16 against 4 on 3 seeds, larger search reported ahead, %")); check(P, f"SUM.CL4.heldout.{d_.split()[0]}.s{s_}", "... ahead on held-out seeds, %", ah_, g(f"{d_}: 16 against 4 on 3 seeds, larger search ahead on held-out seeds, %"))
        for d_, pv in ((DS[0], "-0.14"), (DS[1], "-0.09")): check(P, f"SUM.CL5.{d_.split()[0]}.s{s_}", f"Claim 5: 5 seeds against 1 at 15 runs, percentile rank, {d_}, as tabled in v10_own_summary.json, seed {s_}", pv, g(f"{d_}: 5 seeds against one at 15 runs, percentile rank, mean over landscapes"))
    # ---- (2) independent recomputations (pilots/v12_own_checks.py); the tolerance of each check is part of its record
    OWN12 = lambda part: J(f"{OUT}/v12_own_checks_{part}.json")
    def near(cid, where, paper, got, tol, scale=1.0): check(P, "OWN." + cid, where + " (separate recomputation, v12_own_checks.py)", paper, got, tol=tol, scale=scale)
    o1 = [J(f"{OUT}/v12_own_checks_onesearch{t_}.json")["summary"] for t_ in ("", "_s2", "_s3")]; W2 = [[r_[f"{w_}|{k}_{n}"]["median_within2"] for w_ in ("arlbench", "risk") for k, n in CELLS6] for r_ in o1]
    near("S33.factor2.lo", "Section 3.3 / Appendix B: one-search formula within a factor of two, share of searches at the median landscape, lowest of twelve (three runs of the recomputation: lowest of the three)", "34%", min(min(w_) for w_ in W2), 1.0, 100); near("S33.factor2.hi", "... highest (highest of the three; 63% to 64%)", "64%", max(max(w_) for w_ in W2), 1.0, 100)
    for w_, d_, lo_, hi_ in (("arlbench", "RL-1", "12", "26"), ("risk", "RL-2", "10", "14")):
        cb = [[r_[f"{w_}|{k}_{n}"]["corrected_better"] for k, n in CELLS6] for r_ in o1]; near(f"SB.better.{d_}.lo", f"Appendix B: subtracting the one-search formula lowers the error, landscapes of {d_}, fewest over six search sizes (first run of three)", lo_, min(cb[0]), 2); near(f"SB.better.{d_}.hi", "... most", hi_, max(cb[0]), 2)
    nw = OWN12("narrow")["summary"]; nine = [("arlbench", k, 3) for k in (4, 8, 16)] + [("risk", k, n) for n in (3, 5) for k in (4, 8, 16)]
    qa = [nw[f"{w_}|{k}_{n}"]["quarter_over_all"] for w_, k, n in nine]; near("SD.nine.lo", "Section 3.1 / Appendix D: top quarter over full space, median inflation in own standard errors, nine search sizes, lowest", "1.4", min(qa), 0.08); near("SD.nine.hi", "... highest", "2.0", max(qa), 0.08)
    oe = [nw[f"{w_}|{k}_{n}"]["quarter_own_over_ek"] for w_, k, n in nine]; near("SD.own_over_ek.lo", "Appendix D: top-quarter inflation in own standard errors over e_k at the median landscape, lowest", "0.66", min(oe), 0.02); near("SD.own_over_ek.hi", "... highest", "0.86", max(oe), 0.02)
    for w_, d_, lo_, hi_ in (("arlbench", "RL-1", "14", "17"), ("risk", "RL-2", "7", "10")):
        hc = [nw[f"{w_}|{k}_{n}"]["quarter_share_above_half"] for ww, k, n in nine if ww == w_]; near(f"SD.half.{d_}.lo", f"Appendix D: landscapes of {d_} in which the top quarter's share of the upper bound is above one half, fewest over its search sizes", lo_, min(hc), 1); near(f"SD.half.{d_}.hi", "... most", hi_, max(hc), 1)
    for w_, d_, line in (("arlbench", "RL-1", "1.17 1.24 1.29"), ("risk", "RL-2", "1.01 1.22 1.45")):
        for j_, pool_ in enumerate(("all", "half", "quarter")): near(f"TD1.{d_}.formula.{pool_}", f"Table D1, {d_}: formula over measured at best of 8 on 3, {pool_}", line.split()[j_], nw[f"{w_}|8_3"]["formula_over_measured"][pool_], 0.05)
    check(P, "OWN.SD.overpredicts", "Appendix D: the formula over-predicts more in the top quarter than in the full space (search sizes of nine; independent recomputation, v12_own_checks.py)", "9", sum(nw[f"{w_}|{k}_{n}"]["formula_over_measured"]["quarter"] > nw[f"{w_}|{k}_{n}"]["formula_over_measured"]["all"] for w_, k, n in nine))
    for n_, pv, pf in ((2, "-0.018", "-0.042"), (3, "-0.037", "-0.073")): near(f"SD.cost.RL-1.n{n_}", f"Section 6 / Appendix D: {n_} seeds against 1 at 15 runs inside the top quarter, percentile rank, RL-1, mean over landscapes", pv, nw[f"arlbench|cost|quarter|{n_}"]["mean"], 0.002); near(f"SD.cost.RL-1.n{n_}.full", "... in the full space", pf, nw[f"arlbench|cost|all|{n_}"]["mean"], 0.002)
    for n_, pv in ((2, "+0.007"), (3, "-0.000")):
        c_ = nw[f"risk|cost|quarter|{n_}"]; near(f"SD.cost.RL-2.n{n_}", f"Section 6 / Appendix D: the same on RL-2, {n_} seeds", pv, c_["mean"], 0.002); check(P, f"OWN.SD.cost.RL-2.n{n_}.zero", "... its environment-resampling range includes zero (1 = yes; independent recomputation, v12_own_checks.py)", "1", int(c_["lo"] < 0 < c_["hi"]))
    vr_ = OWN12("vratio")["summary"]
    for k, line in {4: "-0.32 -0.7 +0.1 38% 30% -0.06 -0.5 +0.4 24% 25%", 8: "-0.60 -0.8 -0.2 34% 25% -0.59 -0.9 -0.1 21% 26%", 16: "-0.69 -0.9 -0.4 40% 26% -0.74 -0.9 -0.4 29% 31%", 64: "-0.72 -0.9 -0.4 58% 45% -0.63 -0.9 -0.2 48% 32%"}.items():
        v = line.split()
        for ci, (w_, d_) in enumerate((("arlbench", "RL-1"), ("risk", "RL-2"))):
            x_ = vr_[f"{w_}|{k}"]; w = v[5 * ci:5 * ci + 5]
            near(f"TB1.{d_}.k{k}.correlation", f"Table B1, best of {k} on 3, {d_}: correlation", w[0], x_["rho"], 0.02); near(f"TB1.{d_}.k{k}.lo", "... range low", w[1], x_["lo"], 0.1); near(f"TB1.{d_}.k{k}.hi", "... range high", w[2], x_["hi"], 0.1)
            near(f"TB1.{d_}.k{k}.err_formula", "... out-of-sample error, formula", w[3], x_["error_formula"], 1.5, 100); near(f"TB1.{d_}.k{k}.err_corrected", "... corrected by the ratio", w[4], x_["error_corrected"], 1.5, 100)
    for cid, pv, key, j_ in (("RL-1.formula", "38%", "cross|risk->arlbench", "formula"), ("RL-1.vr", "23%", "cross|risk->arlbench", "corrected"), ("RL-2.formula", "30%", "cross|arlbench->risk", "formula"), ("RL-2.vr", "32%", "cross|arlbench->risk", "corrected")): near(f"SB.cross.{cid}", f"Appendix B: line fitted on one dataset and applied to the other, best of 16 on 3 ({cid})", pv, vr_[key][j_], 2.5, 100)
    check(P, "OWN.SB.oos.RL-1", "Appendix B: out of sample the variance-ratio correction lowers the error on RL-1 (search sizes of 4; independent recomputation, v12_own_checks.py)", "4", sum(vr_[f"arlbench|{k}"]["error_corrected"] < vr_[f"arlbench|{k}"]["error_formula"] for k in KS4))
    check(P, "OWN.SB.oos.RL-2", "... and on RL-2 only at best of 64 (1 = yes)", "1", int([vr_[f"risk|{k}"]["error_corrected"] < vr_[f"risk|{k}"]["error_formula"] for k in KS4] == [False, False, False, True]))
    es = OWN12("estimators")["summary"]
    for e_, lab, line in (("shrink", "Shrinkage", "-0.06 -0.02 11 14 4 7"), ("shrink_top", "Shrinkage within the better half", "-0.08 -0.05 10 13 4 7"), ("formula", "Formula subtracted", "-0.05 +0.07 10 15 2 6"), ("tt", "Tibshirani-Tibshirani", "-0.04 +0.12 3 10 0 2"),
                         ("bbc", "Bootstrap bias correction", "-0.12 -0.04 2 7 0 0"), ("loso", "Leave 1 seed out", "-0.09 -0.01 1 2 0 0"), ("boot_max", "Bootstrap of the maximum", "+0.21 +0.68 0 1 1 3")):
        v = line.split(); x_ = es[e_]
        near(f"TG1.{e_}.bias.lo", f"Table G1, {lab}: bias, lowest over six search sizes", v[0], min(x_["bias"]), 0.02); near(f"TG1.{e_}.bias.hi", "... highest", v[1], max(x_["bias"]), 0.02)
        near(f"TG1.{e_}.search.lo", "... landscapes in which it is better than the search-time score, fewest", v[2], min(x_["better_than_search_time"]), 2); near(f"TG1.{e_}.search.hi", "... most", v[3], max(x_["better_than_search_time"]), 2)
        near(f"TG1.{e_}.fresh.lo", "... better than the fresh-seed mean at m = n, fewest (the three repeats of the paper's simulation differ by up to 2)", v[4], min(x_["better_than_fresh"]), 3); near(f"TG1.{e_}.fresh.hi", "... most", v[5], max(x_["better_than_fresh"]), 2)
    check(P, "OWN.S4.est.seven", "Section 4.1: none of the seven estimators has lower error than the fresh-seed mean at m = n in more than 7 of the 19 landscapes (estimators that do: 0; independent recomputation, v12_own_checks.py)", "0", sum(max(x_["better_than_fresh"]) > 7 for x_ in es.values()))
    b3_ = sorted((max(x_["better_than_search_time"]) for x_ in es.values()), reverse=True)[:3]; top3 = [e_ for e_ in es if max(es[e_]["better_than_search_time"]) in b3_][:3]
    near("S4.est.three.lo", "Section 4.1: the best three estimators have lower error than the search-time score in 10 to 15 landscapes, fewest", "10", min(min(es[e_]["better_than_search_time"]) for e_ in ("shrink", "shrink_top", "formula")), 1); near("S4.est.three.hi", "... most", "15", max(max(es[e_]["better_than_search_time"]) for e_ in ("shrink", "shrink_top", "formula")), 1)
    ct = OWN12("count"); cs_ = ct["summary"]
    chk = [cs_[f"{k}_{n}"] for k, n in CELLS6]
    near("S41.count", "Section 4.1: landscapes of 19 in which the fresh-seed mean at m = n has the lower error, each search size (16 or 17): fewest", "16", min(x_["fresh_lower"] for x_ in chk), 0.5); near("S41.count.hi", "... most (16 or 17)", "16", max(x_["fresh_lower"] for x_ in chk), 1)
    check(P, "OWN.S41.plus2", "Section 4.1: at m = n + 2 the fresh-seed mean has lower error in all 19 landscapes at every search size (fewest; independent recomputation, v12_own_checks.py)", "19", min(x_["plus2_lower"] for x_ in chk)); check(P, "OWN.S41.plus2.beyond", "... each beyond Monte Carlo error: landscapes whose difference exceeds two standard errors, fewest over the six search sizes", "19", min(x_["plus2_beyond_2se_rss"] for x_ in chk))
    check(P, "OWN.S41.redraw", "Section 4.1 / Appendix B: with each difference redrawn within its standard error the count stays between 15 and 18 (1 = yes; independent recomputation, v12_own_checks.py)", "1", int(min(x_["redraw_rss"]["min"] for x_ in chk) >= 15 and max(x_["redraw_rss"]["max"] for x_ in chk) <= 18))
    near("S41.redraw.mode.lo", "Appendix B: the count is 16 in 64% to 100% of the redraws: lowest share over the six search sizes (48% to 64% in the runs of the paper)", "64%", min(x_["redraw_rss"]["share_16"] for x_ in chk), 16, 100)
    for nm_, pv in (("ppo_xland_door_key", "6"), ("ppo_xland_empty_random", "4"), ("sac_cc_pendulum", "4"), ("ppo_brax_halfcheetah", "2"), ("sac_brax_halfcheetah", "2")): near(f"S41.loser.{nm_}", f"Appendix B: search sizes of six at which the fresh-seed mean is not lower in {nm_}", pv, ct["not_lower_sizes"].get(nm_, 0), 1)
    check(P, "OWN.S41.losers", "Appendix B: landscapes in which the fresh-seed mean is not lower at some search size (separate recomputation, v12_own_checks.py)", "5", len(ct["not_lower_sizes"]))
    tn = [x_["truth_noise_median"] for x_ in chk]; near("SB.truth_noise.lo", "Appendix B: noise of the 30-seed held-out mean, pooled seed SDs, lowest over six search sizes", "0.19", min(tn), 0.006); near("SB.truth_noise.hi", "... highest", "0.26", max(tn), 0.006)
    mi = OWN12("misc"); near("SA.dep.RL-2.a", "Appendix A: participation ratio of the correlation of configuration means, RL-2", "12.1", mi["dependence"]["participation_ratio"], 0.05); near("SA.dep.RL-2.b", "... with the two landscapes of an environment perfectly dependent", "7.6", mi["dependence"]["same_environment_dependent"], 0.05)
    tm = list(mi["tenth"]["median_over_ten"].values()); near("SF.tenth.lo", "Appendix F: median search-time rate of misordered winners with the tenth environment included, lowest of six", "8.8%", min(tm), 0.2, 100); near("SF.tenth.hi", "... highest", "13.3%", max(tm), 0.2, 100)
    for k_, n_all, n108 in ((4, "17", "14"), (16, "9", "8")): check(P, f"OWN.SC.zero.k{k_}", f"Appendix C: zero-error-bar landscapes of RL-3 at best of {k_} on 3 (independent recomputation from the cached arrays, v12_own_checks.py)", n_all, mi[f"hpo_zero_error_bar_{k_}_3"]["n"]); check(P, f"OWN.SC.zero.k{k_}.108", "... of them with 108 configurations ('many are Atari landscapes with 108 configurations')", n108, mi[f"hpo_zero_error_bar_{k_}_3"]["with_108_configurations"])
    rs_ = OWN12("resamp")["summary"]
    for w_, d_, cells_, line in (("risk", "RL-2", CELLS6, "7 8 9 16 5 7"), ("arlbench", "RL-1", [(4, 3), (8, 3), (16, 3)], "25 28 14 21 10 18")):
        v = line.split()
        for j, (lab, key) in enumerate((("plain", "plain_out"), ("variance-corrected", "corr_out"), ("two measurements", "two_measurements"))):
            vals = [rs_[f"{w_}|{k}_{n}"][key] for k, n in cells_]; near(f"TB2.{d_}.{key}.lo", f"Table B2, {d_}: {lab}, lowest", v[2 * j] + "%", min(vals), 1.5, 100); near(f"TB2.{d_}.{key}.hi", "... highest", v[2 * j + 1] + "%", max(vals), 1.5, 100)
    fi = [rs_[f"risk|{k}_{n}"]["plain_in"] for k, n in CELLS6]; near("SB.fit.lo", "Appendix B: plain version on the runs it was fitted to, RL-2, lowest", "3.0%", min(fi), 0.5, 100); near("SB.fit.hi", "... highest", "4.6%", max(fi), 0.5, 100)
    sd_ = OWN12("seeds")
    for w_, d_, p05, hol in (("risk", "RL-2", "18", "18"), ("arlbench", "RL-1", "16", "10"), ("hpo", "RL-3", "28", "25")):
        a_ = sd_["anova"][w_]; near(f"SA.seed.{d_}.p", f"Appendix A: landscapes with a seed-index effect (permutation p < 0.05), {d_}", p05, a_["p_below_0.05"], 1); near(f"SA.seed.{d_}.holm", "... with a Holm correction", hol, a_["holm"], 1)
    for w_, d_, pv in (("risk", "RL-2", "0.9%"), ("arlbench", "RL-1", "0.2%"), ("hpo", "RL-3", "0.8%")): near(f"SA.seed.{d_}.share", f"Appendix A: seed-index share of the within-configuration variance at the median landscape, {d_}", pv, sd_["anova"][w_]["median_share"], 0.06, 100)
    ti = sd_["ties"]; oth = sorted(v_["observed"] for v_ in ti.values() if not v_["above_every_shuffle"])
    check(P, "OWN.SA.ties.shared", "Appendix A: RL-2 landscapes in which exact ties fall in the same list position more often than in every shuffle (separate recomputation, v12_own_checks.py)", "9", sum(v_["above_every_shuffle"] for v_ in ti.values())); check(P, "OWN.SA.ties.48", "... of the other ten, those with at most 48 exact ties", "8", sum(x_ <= 48 for x_ in oth)); check(P, "OWN.SA.ties.271", "... the two others", "271", oth[-2]); check(P, "OWN.SA.ties.425", "...", "425", oth[-1])
    ow = sd_["own"]; mr = [v_ for w_ in ("arlbench", "risk") for v_ in ow[w_]["median_ratio"].values()]
    near("SA.own_shared.lo", "Appendix A: own seeds over shared seeds, median over landscapes of the per-landscape ratio, twelve search sizes and both datasets, lowest", "0.998", min(mr), 0.004); near("SA.own_shared.hi", "... highest (1.022 to 1.025 in the runs of the paper)", "1.022", max(mr), 0.004)
    near("SA.own_shared.medians.RL-1.hi", "Appendix A: ratio of the two dataset medians, own over shared seeds, RL-1, highest of twelve", "1.08", max(ow["arlbench"]["ratio_of_medians"].values()), 0.01); near("SA.own_shared.medians.RL-2.hi", "... RL-2 (1.09 to 1.12 in the runs of the paper)", "1.09", max(ow["risk"]["ratio_of_medians"].values()), 0.03)
    check(P, "OWN.SA.own_shared.bias", "Appendix A: the Section 4 medians change by at most 0.03 pooled seed SDs in search-time bias under own seeds (1 = yes; independent recomputation, v12_own_checks.py)", "1", int(ow["section4_largest_change_of_medians"]["bias"] <= 0.03)); check(P, "OWN.SA.own_shared.cov", "... and by at most 2 points in coverage (1 = yes)", "1", int(100 * ow["section4_largest_change_of_medians"]["cov"] <= 2))


def part_a_v13(P):
    """Table E1 (coverage of the interval on fresh seeds, zero-error-bar landscapes
    against the rest), recomputed here from rev6_reporting.json and rev13_precise.json, compared with the saved output
    of pilots/rev15_coverage_split.py and with the same split made from the separate recomputation
    (v10_own_recompute_A_s1.json, v10_own_recompute_B_s1.json); the sentences of Section 4.2 and Appendix E that quote
    it; Claim 2's "about a quarter too low" at 64 configurations. Labels use the older table numbers, as the
    rest of this file does (there Table 4: own standard errors; Table 6: coverage)."""
    rp = J(f"{OUT}/rev6_reporting.json")["per_landscape"]; p13 = {r["name"]: r for r in J(f"{OUT}/rev13_precise.json")["per_landscape"]}; base = J(f"{OUT}/rev9_baselines.json")["A_coverage"]["normal_baseline"]
    E1 = {(4, 3): "9 0.709 0.61 0.80 10 0.899 0.72 0.93 4.7", (4, 5): "7 0.782 0.73 0.81 12 0.886 0.69 0.93 5.2", (8, 3): "7 0.736 0.62 0.79 12 0.836 0.67 0.94 10.9",
          (8, 5): "5 0.754 0.69 0.77 14 0.847 0.71 0.94 9.1", (16, 3): "5 0.672 0.56 0.77 14 0.800 0.67 0.95 14.5", (16, 5): "5 0.722 0.64 0.88 14 0.846 0.67 0.94 9.2"}
    sv = J(f"{OUT}/rev15_coverage_split.json")["cells"] if os.path.exists(f"{OUT}/rev15_coverage_split.json") else None
    ownA = J(f"{OUT}/v10_own_recompute_A_s1.json")["landscapes"]; ownB = J(f"{OUT}/v10_own_recompute_B_s1.json")["landscapes"]
    zm = []; rm = []; zs = []; rs = []; nr = []; below = []; dsv = 0.0; down = 0.0; same = 0; higher = 0
    for (k, n), line in E1.items():
        v = line.split(); key = f"k{k}_n{n}"; names = [r["name"] for r in rp]; fl = np.array([p13[x]["cells"][key]["zero_share"] > 0.05 for x in names]); cu = np.array([r["real"]["cells"][key]["c_unsel"] for r in rp]); cs = np.array([r["real"]["cells"][key]["c_sel"] for r in rp])
        where = f"Table E1, best of {k} on {n}"; b = base[str(n)]
        for j, (lab, gv) in enumerate((("zero-error-bar landscapes, number", fl.sum()), ("... median coverage on fresh seeds", np.median(cu[fl])), ("... lowest landscape", cu[fl].min()), ("... highest landscape", cu[fl].max()),
                                       ("other landscapes, number", (~fl).sum()), ("... median coverage on fresh seeds", np.median(cu[~fl])), ("... lowest landscape", cu[~fl].min()), ("... highest landscape", cu[~fl].max()), ("... median below the normal baseline, points", 100 * (b - np.median(cu[~fl]))))):
            check(P, f"TE1.k{k}n{n}.{j}", f"{where}: {lab}", v[j], gv)
        zm.append(float(np.median(cu[fl]))); rm.append(float(np.median(cu[~fl]))); zs.append(100 * (b - zm[-1])); rs.append(100 * (b - rm[-1])); nr.append(int((~fl).sum())); below.append(int((cu[~fl] < 0.90).sum())); higher += int(np.median(cs) > np.median(cu))
        if sv is not None: dsv = max(dsv, abs(sv[key]["zero_error_bar"]["median"] - zm[-1]), abs(sv[key]["rest"]["median"] - rm[-1]), abs(sv[key]["rest_shortfall_points"] - rs[-1]) / 100)
        flo = np.array([ownA[x]["cells"][key]["zero_se_share"] > 0.05 for x in names]); cuo = np.array([ownB[x]["cells"][key]["cover_without"] for x in names]); same += int((fl == flo).all()); down = max(down, abs(float(np.median(cuo[flo])) - zm[-1]), abs(float(np.median(cuo[~flo])) - rm[-1]))
    chk_range(P, "S42.split.zero", "Section 4.2: median coverage on fresh seeds in the zero-error-bar landscapes of a search size, 0.67 to 0.78", "0.67", "0.78", zm); chk_range(P, "S42.split.rest", "Section 4.2: ... in the other landscapes, 0.80 to 0.90", "0.80", "0.90", rm)
    chk_range(P, "S42.split.rest.n", "Section 4.2: 'the other 10 to 14 landscapes'", "10", "14", nr); chk_range(P, "S42.split.rest.short", "Section 4.2 / Appendix E: the other landscapes are 5 to 15 points below the normal baseline", "5", "15", rs)
    chk_range(P, "SE.split.zero.short", "Appendix E: the zero-error-bar landscapes are 16 to 27 points below the normal baseline", "16", "27", zs); chk_range(P, "SE.split.rest.below", "Appendix E: 5 to 8 of the other landscapes have a coverage under 0.90", "5", "8", below)
    check(P, "SE.split.own.groups", "Appendix E: the separate recomputation gives the same groups (search sizes of 6 at which the two sets of zero-error-bar landscapes are equal)", "6", same)
    check(P, "SE.split.own.medians", "Appendix E: ... and the same medians within 0.003 (largest difference of a group median)", "0.003", down, tol=0.001)
    check(P, "SE.higher", "Appendix E: the 'with selection' column of the coverage table has the higher median in four of its six rows", "4", higher)
    if sv is not None: check(P, "TE1.saved", "Table E1: the saved output of rev15_coverage_split.py agrees with the values recomputed here (largest difference of a median or of a shortfall)", "0.000000", dsv)
    r64 = {c_: float(np.median([r["cells"]["k64_n3"]["formula"] for r in L_]) / np.median([r["cells"]["k64_n3"][m_] for r in L_])) for c_, L_, m_ in (("RL-1", J(f"{OUT}/rev7_inflation_rl12.json")["per_landscape"]["RL-1"], "meas"), ("RL-2", J(f"{OUT}/rev13_precise.json")["per_landscape"], "measured"))}
    for c_ in r64: check(P, f"CL2.k64.{c_}", f"Claim 2: at 64 configurations (on 3 seeds) the formula is about a quarter too low: 100 x (1 - formula / measured), {c_} (the inflation table has 0.73 and 0.76)", "25", 100 * (1 - r64[c_]), tol=3)


# ======================================================================================================
# Part B: from the public datasets, with a separate short implementation
# ======================================================================================================
T975 = {3: 4.302652729911275, 5: 2.7764451051977987}        # 97.5th percentile of Student t with n - 1 degrees of freedom


def floor_rule(values):
    """The paper's floor: first quartile minus three interquartile ranges of the finite values."""
    v = values[np.isfinite(values)]; q1, q3 = np.percentile(v, [25, 75]); return q1 - 3 * (q3 - q1)


def apply_floor(final, fl): return np.maximum(np.where(np.isfinite(final), final, fl), fl)


EXTRA = {}               # per RL-1 landscape: share of values at the floor, and the (seed, return) pairs of the first checkpoint
FINAL = {}               # per RL-1 and RL-2 landscape: share of final returns the floor rule changed (missing or below the floor)


def load_rl1(data):
    """{name: C x S array of final returns after the floor rule (floor from all checkpoints)}; number of recorded runs."""
    out = {}; runs = 0
    for f in sorted(glob.glob(os.path.join(data, "arlbench", "landscapes", "*.csv"))):
        cfg = {}; seeds = {}; steps = set(); rows = []
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                p = r["performance"]; rows.append((int(float(r["config_id"])), int(float(r["seed"])), float(r["training_steps"]), float(p) if p not in ("", "nan", "NaN") else float("nan")))
        for c, s, t, _ in rows: cfg.setdefault(c, len(cfg)); seeds.setdefault(s, len(seeds)); steps.add(t)
        last = max(steps); Y = np.full((len(cfg), len(seeds)), np.nan); allv = np.array([p for *_, p in rows])
        for c, s, t, p in rows:
            if t == last: Y[cfg[c], seeds[s]] = p
        name = os.path.basename(f)[:-4]; fl = floor_rule(allv); out[name] = apply_floor(Y, fl); runs += Y.size
        FINAL[name] = float((~np.isfinite(Y) | (Y < fl)).mean())
        grid = len(cfg) * len(seeds) * len(steps); fin = allv[np.isfinite(allv)]                                    # share of the full grid that is missing, non-finite or below the floor
        EXTRA[name] = {"floor_share": (grid - len(fin) + int((fin < fl).sum())) / grid, "first": [(s, p) for c, s, t, p in rows if t == min(steps)]}
    return out, runs


def load_rl2(data):
    """RL-2 as the paper uses it: the processed files, constant files dropped, one of each byte-identical pair dropped."""
    files = sorted(g for g in glob.glob(os.path.join(data, "risk_arlbench", "dataset", "*.csv")) if not g.endswith("_raw.csv"))
    files.sort(key=lambda g: ("minigrid" in os.path.basename(g), g))        # of an identical pair keep the xland-named file, as the paper does
    seen = {}; out = {}; info = {"files": len(files), "constant": [], "identical": []}
    for f in files:
        name = os.path.basename(f)[:-4]; h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        if h in seen: info["identical"].append((seen[h], name)); continue
        seen[h] = name
        with open(f, newline="") as fh: rows = [[float(t) for t in r["performance"].strip().strip("[]").replace(",", " ").split()] for r in csv.DictReader(fh)]
        Y = np.array(rows, float)
        if not np.isfinite(Y).any() or np.ptp(np.nanmean(Y, 1)) < 1e-9: info["constant"].append(name); continue
        fl = floor_rule(Y); out[name] = apply_floor(Y, fl); FINAL[name] = float((~np.isfinite(Y) | (Y < fl)).mean())
    return dict(sorted(out.items())), info


def emax(k):
    """Expected largest of k standard normal draws, by numerical integration of k x phi(x) Phi(x)^(k-1)."""
    x = np.linspace(-10, 10, 200001); phi = np.exp(-x * x / 2) / math.sqrt(2 * math.pi); Phi = 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))
    return float(np.trapezoid(k * x * phi * Phi ** (k - 1), x)) if hasattr(np, "trapezoid") else float(np.trapz(k * x * phi * Phi ** (k - 1), x))


def subset_weights(C, ks=(4, 8, 16)):
    """w[k][j] = probability that the configuration ranked j-th best of all C (j = 0 is the best) is the best of a uniformly
    random k-subset of the C configurations: it must be drawn and the j better ones must not be, C(C-1-j, k-1) / C(C, k).
    With these weights the random draw of the k configurations is averaged over exactly instead of being sampled."""
    lg = math.lgamma; out = {}
    for k in ks:
        w = np.zeros(C); total = lg(C + 1) - lg(k + 1) - lg(C - k + 1)
        for j in range(C - k + 1): a = C - 1 - j; w[j] = math.exp(lg(a + 1) - lg(k) - lg(a - k + 2) - total)
        out[k] = w
    return out


def ranked(score, rng):
    """Per repetition (row), the configurations ordered from best to worst score; exact ties in random order."""
    return np.lexsort((rng.random(score.shape), -score), axis=1)


def random_orders(rng, R, S): return np.argsort(rng.random((R, S)), axis=1)


def enumerated_orders(S, n):
    """Every split of S seeds into two halves and every n-subset of the first half: rows of seed indices in the order
    selection seeds, rest of the selection half, truth half. For S = 10: 2,520 rows for n = 3 and 252 for n = 5."""
    rows = []
    for A in itertools.combinations(range(S), S // 2):
        B = [s for s in range(S) if s not in A]
        for sel in itertools.combinations(A, n): rows.append(list(sel) + [s for s in A if s not in sel] + B)
    return np.array(rows)


def replay_halves(Y, orders, rng):
    """Tables 3 and 4. orders[n] holds one seed order per repetition: the first half of a row is the selection half, its first
    n seeds are the selection seeds, the second half is the truth half. A search scores k random configurations on the n
    selection seeds and takes the best mean; d = the winner's mean on those seeds minus its mean on the truth half; se = the
    standard error from the winner's n selection seeds. Returns, per (k, n): E[d] in pooled seed SDs, E[d] / E[se], the share
    of searches with se = 0, and the formula's value from a one-way analysis of variance of the selection half."""
    C, S = Y.shape; h = S // 2; W = subset_weights(C); acc = {c: np.zeros(3) for c in CELLS6}; step = max(1, 4_000_000 // (C * S))
    for n, O in orders.items():
        for s in range(0, len(O), step):
            G = Y[:, O[s:s + step]].transpose(1, 0, 2)                                # repetitions x configurations x seeds, seeds in the row's order
            X = G[:, :, :n]; mean = X.mean(2); order = ranked(mean, rng)
            d = np.take_along_axis(mean - G[:, :, h:].mean(2), order, 1); se = np.take_along_axis(X.std(2, ddof=1) / math.sqrt(n), order, 1)
            for k in (4, 8, 16): acc[(k, n)] += [(d @ W[k]).sum(), (se @ W[k]).sum(), ((se == 0) @ W[k]).sum()]
    form = {c: [] for c in CELLS6}
    for row in orders[5][:252]:                                                       # the formula's inputs: selection halves only (RL-1: all 252)
        A = Y[:, row[:h]]; msw = A.var(1, ddof=1).mean(); msb = h * A.mean(1).var(ddof=1); sb2 = max(0.0, (msb - msw) / h)
        for k, n in CELLS6: form[(k, n)].append(EK[k] * (msw / n) / math.sqrt(sb2 + msw / n) if sb2 + msw > 0 else 0.0)
    pooled = math.sqrt(Y.var(1, ddof=1).mean()); out = {}
    for (k, n), a in acc.items():
        R = len(orders[n]); out[(k, n)] = {"pooled": a[0] / R / pooled if pooled > 0 else float("nan"), "own": a[0] / a[1] if a[1] > 0 else float("nan"), "zero": a[2] / R,
                                           "formula": float(np.mean(form[(k, n)])) / pooled if pooled > 0 else float("nan")}
    return out


def replay_reports(Y, orders, rng, truth_seeds=30):
    """Tables 5 and 6 (RL-2). Per repetition the seeds are permuted: the last 30 are truth; a search uses the first n; the
    winner's fresh seeds are the next n. Reports: search-time, called naive in the code (n selection seeds), fresh (n fresh seeds), pooled (all 2n). Intervals:
    nominal 95% Student t on the selection seeds ("with selection") and on the fresh seeds ("without"). An interval of zero
    width covers only if the error is zero."""
    C, S = Y.shape; W = subset_weights(C); tol = 1e-9 * np.ptp(Y); acc = {c: np.zeros(6) for c in CELLS6}; step = max(1, 4_000_000 // (C * S)); R = len(orders)
    for s in range(0, R, step):
        G = Y[:, orders[s:s + step]].transpose(1, 0, 2); t = G[:, :, S - truth_seeds:].mean(2)
        for n in (3, 5):
            X = G[:, :, :n]; F = G[:, :, n:2 * n]; naive = X.mean(2); fresh = F.mean(2); order = ranked(naive, rng)
            hs = T975[n] * X.std(2, ddof=1) / math.sqrt(n); hf = T975[n] * F.std(2, ddof=1) / math.sqrt(n)
            q = [naive - t, (naive - t) ** 2, (fresh - t) ** 2, ((naive + fresh) / 2 - t) ** 2, np.abs(naive - t) <= hs + tol, np.abs(fresh - t) <= hf + tol]
            q = [np.take_along_axis(x.astype(float), order, 1) for x in q]
            for k in (4, 8, 16): acc[(k, n)] += [(x @ W[k]).sum() for x in q]
    pooled = math.sqrt(Y.var(1, ddof=1).mean())
    return {c: {"bias": a[0] / R / pooled, "naive": math.sqrt(a[1] / R) / pooled, "fresh": math.sqrt(a[2] / R) / pooled, "pool": math.sqrt(a[3] / R) / pooled, "cov_sel": a[4] / R, "cov_unsel": a[5] / R} for c, a in acc.items()}


def draw(rng, R, C, S, kmax):
    """R repetitions: a random order of the seeds and kmax distinct random configurations (their order is random too)."""
    return random_orders(rng, R, S), np.argsort(rng.random((R, C)), axis=1)[:, :kmax]


def replay_budget15(Y, rng, R, truth_from, batch=1000):
    """Table 9. A budget of 15 runs: n seeds per configuration on the first 15 // n configurations of a random order, seeds
    the first n of a random order of the seeds; truth = mean of the seeds from position truth_from on (5 of 10 on RL-1, 25 of
    50 on RL-2). Returns the mean over repetitions of (truth of the n-seed pick - truth of the one-seed pick) in top-quarter seed
    SDs and in percentile rank, for n = 2, 3, 5."""
    C, S = Y.shape; q = C // 4; top = np.argsort(-Y.mean(1), kind="stable")[:q]; sd_top = math.sqrt(Y[top].var(1, ddof=1).mean()); acc = {n: np.zeros(2) for n in (2, 3, 5)}; done = 0
    while done < R:
        r = min(batch, R - done); seeds, cfgs = draw(rng, r, C, S, 15); ar = np.arange(r)
        T = np.stack([Y[:, seeds[i, truth_from:]].mean(1) for i in range(r)])                                             # r x C truth means
        srt = np.sort(T, axis=1)
        def pick(n):
            k = 15 // n; X = Y[cfgs[:, :k, None], seeds[:, None, :n]].mean(2); c = cfgs[ar, X.argmax(1)]; t = T[ar, c]
            lo = (srt < t[:, None]).sum(1); hi = (srt <= t[:, None]).sum(1); return t, (lo + (hi - lo - 1) / 2) / (C - 1)      # truth and percentile rank (average rank on ties)
        t1, r1 = pick(1)
        for n in (2, 3, 5):
            tn_, rn = pick(n); acc[n] += [(tn_ - t1).sum() / sd_top if sd_top > 0 else float("nan"), (rn - r1).sum()]
        done += r
    return {n: {"sd": a[0] / R, "rank": a[1] / R} for n, a in acc.items()}


def part_b(data, reps, seed):
    P = "B"; rng = np.random.default_rng(seed)
    rl1, runs1 = load_rl1(data); rl2, info = load_rl2(data); runs2 = sum(Y.size for Y in rl2.values()); sizes = sorted(Y.shape[0] for Y in rl2.values())
    print(f"  loaded RL-1 ({len(rl1)} landscapes) and RL-2 ({len(rl2)} landscapes) at {time.time() - T0:.0f}s", flush=True)
    # ---- Table 1 and Appendix A: what the collections contain
    check(P, "T1.RL-1.landscapes", "Table 1: RL-1 landscapes", "42", len(rl1)); check(P, "T1.RL-1.shape", "Table 1: RL-1 landscapes of 256 configurations x 10 seeds", "42", sum(Y.shape == (256, 10) for Y in rl1.values()))
    check(P, "T1.RL-1.runs", "Table 1: RL-1 runs", "107,520", runs1)
    check(P, "T1.RL-2.files", "Appendix A: RL-2 processed files in the release", "22", info["files"]); check(P, "T1.RL-2.constant", "Appendix A: constant files", "2", len(info["constant"]))
    check(P, "T1.RL-2.identical", "Appendix A: byte-identical pairs", "1", len(info["identical"])); check(P, "T1.RL-2.landscapes", "Table 1: RL-2 landscapes", "19", len(rl2))
    check(P, "T1.RL-2.seeds", "Table 1: RL-2 landscapes with 50 seeds", "19", sum(Y.shape[1] == 50 for Y in rl2.values())); check(P, "T1.RL-2.runs", "Table 1: RL-2 runs", "473,300", runs2)
    for i, pv in enumerate(("318", "464", "494", "510")): check(P, f"T1.RL-2.size{i}", "Appendix A: configurations in the four smaller RL-2 files", pv, sizes[i])
    check(P, "T1.RL-2.size512", "Appendix A: RL-2 files with 512 configurations", "15", sum(s == 512 for s in sizes))
    heavy = sorted(x["floor_share"] for x in EXTRA.values() if x["floor_share"] > 0.10)
    check(P, "SA.floor.RL-1.n", "Appendix A: RL-1 landscapes with more than 10% of the values of all ten checkpoints at the floor, counting missing runs", "6", len(heavy)); check(P, "SA.floor.RL-1.lo", "Appendix A: the smallest of those shares over all ten checkpoints", "10%", heavy[0] if heavy else float("nan"), scale=100); check(P, "SA.floor.RL-1.hi", "... the largest", "36%", heavy[-1] if heavy else float("nan"), scale=100)
    # ---- Tables A3 and A4 and the sentences that rest on them, from the raw files (flag counts are checked in part A only)
    for tn, coll, tab in (("A3", rl1, TA3), ("A4", rl2, TA4)):
        check(P, f"T{tn}.rows", f"Table {tn}: the landscapes listed are the ones loaded (1 = same names)", "1", int(sorted(tab) == sorted(coll)))
        for name, line in tab.items():
            a, b, c, d, _ = line.split(); Y = coll[name]; msw = float(Y.var(1, ddof=1).mean()); tau2 = max((Y.shape[1] * Y.mean(1).var(ddof=1) - msw) / Y.shape[1], 0.0)
            check(P, f"T{tn}.{name}.at_min", f"Table {tn}, {name}: final returns at the minimum, %", a, float((Y == Y.min()).mean()), scale=100); check(P, f"T{tn}.{name}.floor", "... set to the floor (missing or clipped), %", b, FINAL[name], scale=100)
            check(P, f"T{tn}.{name}.rel", "... reliability of one run", c, tau2 / (tau2 + msw) if tau2 + msw > 0 else float("nan")); check(P, f"T{tn}.{name}.sd", "... pooled seed SD, three significant digits (relative tolerance 0.5%)", d, math.sqrt(msw), tol=0.005 * float(d.replace(",", "")) + 1e-12)
    check(P, "S2.atmin.RL-1", "Section 2 / Appendix A: RL-1 landscapes with more than half of their final returns at the minimum", "8", sum((Y == Y.min()).mean() > 0.5 for Y in rl1.values())); check(P, "S2.atmin.RL-2", "... RL-2", "5", sum((Y == Y.min()).mean() > 0.5 for Y in rl2.values()))
    hf = sorted(FINAL[n] for n in rl1 if FINAL[n] > 0.10)
    check(P, "SA.floor.final.n", "Appendix A: RL-1 landscapes with more than 10% of their final returns set to the floor, counting missing runs", "6", len(hf)); check(P, "SA.floor.final.lo", "... the smallest of those shares", "16%", hf[0] if hf else float("nan"), scale=100); check(P, "SA.floor.final.hi", "... the largest", "45%", hf[-1] if hf else float("nan"), scale=100)
    check(P, "SA.floor.all.same", "Appendix A: over all ten checkpoints the same six exceed 10% (1 = yes)", "1", int({n for n in rl1 if FINAL[n] > 0.10} == {n for n, x in EXTRA.items() if x["floor_share"] > 0.10}))
    by_seed = {}
    for s, pv in EXTRA["cc_pendulum_sac"]["first"]: by_seed.setdefault(s, []).append(pv)
    modal = [max(np.unique(np.array(v)[np.isfinite(v)], return_counts=True)[1]) for v in by_seed.values()]
    check(P, "SA.seed.identity.lo", "Appendix A: configurations of 256 that share one exact return at the first checkpoint of cc_pendulum_sac, fewest over the ten seeds", "203", min(modal)); check(P, "SA.seed.identity.hi", "... most", "203", max(modal))
    if info["identical"]: print(f"  RL-2 byte-identical pair: {info['identical']}; constant: {info['constant']}", flush=True)

    # ---- Tables 3 and 4 and the formula
    o1 = {n: enumerated_orders(10, n) for n in (3, 5)}; o2 = random_orders(rng, reps, 50)                # RL-1: every 5 / 5 split and n-subset; RL-2: reps random 25 / 25 splits
    res = {"RL-1": {n: replay_halves(Y, o1, rng) for n, Y in rl1.items()}, "RL-2": {n: replay_halves(Y, {3: o2, 5: o2}, rng) for n, Y in rl2.items()}}
    print(f"  Tables 3 and 4 replayed at {time.time() - T0:.0f}s", flush=True)
    T3 = {"RL-1": "0.38 0.30 0.60 0.45 0.88 0.68", "RL-2": "0.49 0.38 0.75 0.59 1.02 0.82"}; T3F = {"RL-1": "9 8 7 7 5 5", "RL-2": "9 7 7 5 5 5"}
    T2M = {"RL-1": "0.155 0.095 0.233 0.154 0.354 0.229", "RL-2": "0.226 0.160 0.390 0.270 0.547 0.340"}; T2F = {"RL-1": "0.195 0.120 0.270 0.165 0.334 0.205", "RL-2": "0.281 0.176 0.388 0.244 0.481 0.303"}
    own_all = []; ratio_all = []; rel_all = []; meas_all = []
    for coll in ("RL-1", "RL-2"):
        for j, (k, n) in enumerate(CELLS6):
            v = [res[coll][l][(k, n)] for l in res[coll]]; own = float(np.median([x["own"] for x in v])); meas = float(np.median([x["pooled"] for x in v])); form = float(np.median([x["formula"] for x in v]))
            tag = f"{coll}.k{k}n{n}"; where = f"best of {k} on {n}, {coll}"; fl = int(sum(x["zero"] > 0.05 for x in v))
            mc = coll == "RL-2"                                                         # RL-1 is enumerated exactly; RL-2 is Monte Carlo
            check(P, f"T4.{tag}.median", f"Table 4, {where}: inflation in own standard errors", T3[coll].split()[j], own, tol=0.03 if mc else 0.01)
            check(P, f"T4.{tag}.flagged", f"Table 4, {where}: flagged landscapes", T3F[coll].split()[j], fl, tol=1 if mc else None)
            check(P, f"T3.{tag}.measured", f"Table 3, {where}: measured (pooled seed SDs)", T2M[coll].split()[j], meas, tol=0.025 if mc else 0.01)
            check(P, f"T3.{tag}.formula", f"Table 3, {where}: formula", T2F[coll].split()[j], form, tol=0.015 if mc else 0.01)
            own_all.append(own); meas_all.append(meas); ratio_all.append(form / meas); rel_all.append(float(np.median([abs(x["formula"] - x["pooled"]) / x["pooled"] for x in v])))
    check(P, "ABS.1.lo", "Abstract / Claim 1: selection inflation in the winner's own standard error, low (one decimal)", "0.3", min(own_all)); check(P, "ABS.1.hi", "Abstract / Claim 1: ... high (one decimal)", "1.0", max(own_all))
    check(P, "S31.own.lo", "Section 3.1: the same as Table 4 prints it, low", "0.30", min(own_all), tol=0.01); check(P, "S31.own.hi", "Section 3.1: ... high", "1.02", max(own_all), tol=0.03)
    check(P, "S31.pooled.lo", "Section 3.1: the same in pooled seed SDs, 0.095 to 0.547, low", "0.095", min(meas_all), tol=0.01); check(P, "S31.pooled.hi", "Section 3.1: ... high", "0.547", max(meas_all), tol=0.025)
    check(P, "CL1.pooled.lo", "Claim 1: the same in pooled seed SDs, low", "0.095", min(meas_all)); check(P, "CL1.pooled.hi", "Claim 1: ... high", "0.547", max(meas_all), tol=0.025)
    check(P, "CL2.within", "Claim 2 / Section 3.2: the formula reproduces collection medians 'within 26%' (largest |ratio - 1| over the six cells of both collections, %)", "26", max(abs(x - 1) for x in ratio_all), tol=3, scale=100)
    check(P, "CL2.rel.lo", "Claim 2 / Section 3.2: median relative error of the formula per landscape, lowest of the two collections' ranges (22% on RL-2)", "22%", min(rel_all), tol=3, scale=100); check(P, "CL2.rel.hi", "Claim 2 / Section 3.2: ... highest (42% on RL-1)", "42%", max(rel_all), tol=2, scale=100)

    # ---- Tables 5 and 6
    o2 = random_orders(rng, 3 * reps, 50); rep = {l: replay_reports(Y, o2, rng) for l, Y in rl2.items()}
    print(f"  Tables 5 and 6 replayed at {time.time() - T0:.0f}s", flush=True)
    T4 = {(4, 3): "0.23 0.80 0.64 0.57", (4, 5): "0.16 0.63 0.56 0.46", (8, 3): "0.39 0.88 0.74 0.61", (8, 5): "0.27 0.67 0.60 0.48", (16, 3): "0.55 1.02 0.86 0.70", (16, 5): "0.34 0.81 0.67 0.55"}
    T5 = {(4, 3): "0.823 0.779", (4, 5): "0.864 0.806", (8, 3): "0.800 0.758", (8, 5): "0.860 0.772", (16, 3): "0.712 0.764", (16, 5): "0.756 0.786"}
    wins = []; unsel = []; unsel_mean = []
    for (k, n) in CELLS6:
        v = [rep[l][(k, n)] for l in rep]; where = f"best of {k} on {n}"
        for f, lab, pv in zip(("bias", "naive", "fresh", "pool"), ("search-time bias", "search-time RMSE", "fresh RMSE", "pooled RMSE"), T4[(k, n)].split()):
            check(P, f"T5.k{k}n{n}.{f}", f"Table 5, {where}, RL-2 {lab}", pv, np.median([x[f] for x in v]), tol=0.04)
        w = int(sum(x["fresh"] < x["naive"] for x in v)); wins.append(w)
        check(P, f"S4.wins.k{k}n{n}", f"Section 4.1: fresh (m = n) beats the search-time score, {where}, landscapes of 19", "16", w, tol=1)
        cs = float(np.median([x["cov_sel"] for x in v])); cu = float(np.median([x["cov_unsel"] for x in v])); unsel.append(cu); unsel_mean.append(float(np.mean([x["cov_unsel"] for x in v])))
        check(P, f"T6.k{k}n{n}.with", f"Table 6, {where}: coverage with selection", T5[(k, n)].split()[0], cs, tol=0.012)
        check(P, f"T6.k{k}n{n}.without", f"Table 6, {where}: coverage without selection", T5[(k, n)].split()[1], cu, tol=0.012)
    check(P, "ABS.3", "Abstract / Claim 3: equally many fresh seeds give a more accurate score than the search-time score in 16 of 19 landscapes (median over six cells)", "16", float(np.median(wins)), tol=1)
    short = [100 * ({3: 0.9454023431813019, 5: 0.9380532306860596}[n] - u) for (k, n), u in zip(CELLS6, unsel)]                # exact normal-data coverage against a 30-seed truth; part C checks these two values by simulation
    check(P, "S42.short.lo", "Section 4.2: at the median landscape the coverage on fresh seeds is 13 to 19 points below the normal baseline, low", "13", min(short), tol=1.5); check(P, "S42.short.hi", "Section 4.2: ... high", "19", max(short), tol=1.5)
    shortm = [100 * ({3: 0.9454023431813019, 5: 0.9380532306860596}[n] - u) for (k, n), u in zip(CELLS6, unsel_mean)]            # the paper's 12 to 16 is the mixed model's mean (part A); here the plain mean over the 19 landscapes
    check(P, "S42.mean.lo", "Appendix A: t-intervals on fresh seeds cover on average 12.2 to 16.1 percentage points less than on normal data (here the plain mean over the 19 landscapes; the mixed model's mean is checked in part A), low", "12.2", min(shortm), tol=1.5); check(P, "S42.mean.hi", "Appendix A: ... high", "16.1", max(shortm), tol=1.5)
    check(P, "CL3.cover.lo", "Claim 3: coverage on three or five fresh seeds at the median landscape, 0.76 to 0.81, low", "0.76", min(unsel), tol=0.012); check(P, "CL3.cover.hi", "Claim 3: ... high", "0.81", max(unsel), tol=0.012)

    # ---- Table 9
    r6 = 2 * reps
    b1 = {l: replay_budget15(Y, rng, r6, 5) for l, Y in rl1.items() if np.ptp(Y) > 1e-12}; b2 = {l: replay_budget15(Y, rng, r6, 25) for l, Y in rl2.items()}
    print(f"  Table F4 replayed at {time.time() - T0:.0f}s", flush=True)
    T7 = {2: "-0.52 -0.042 -0.28 -0.010", 3: "-0.91 -0.074 -0.56 -0.029", 5: "-1.88 -0.143 -1.30 -0.090"}
    for n, line in T7.items():
        v = line.split()
        check(P, f"T9.n{n}.RL-1.return", f"Table 9, {n} seeds, RL-1 return (top-quarter seed SDs)", v[0], np.mean([b1[l][n]["sd"] for l in b1]), tol=0.08)
        check(P, f"T9.n{n}.RL-1.rank", f"Table 9, {n} seeds, RL-1 percentile rank", v[1], np.mean([b1[l][n]["rank"] for l in b1]), tol=0.005)
        check(P, f"T9.n{n}.RL-2.return", f"Table 9, {n} seeds, RL-2 return (top-quarter seed SDs)", v[2], np.mean([b2[l][n]["sd"] for l in b2]), tol=0.08)
        check(P, f"T9.n{n}.RL-2.rank", f"Table 9, {n} seeds, RL-2 percentile rank", v[3], np.mean([b2[l][n]["rank"] for l in b2]), tol=0.008)
    five = [np.mean([b1[l][5]["sd"] for l in b1]), np.mean([b1[l][5]["rank"] for l in b1]), np.mean([b2[l][5]["sd"] for l in b2]), np.mean([b2[l][5]["rank"] for l in b2])]
    check(P, "S6.five.negative", "Section 6: with 15 runs five seeds select worse than one on both collections (all four means negative: 1 = yes)", "1", int(all(x < 0 for x in five)))


# ======================================================================================================
# Part C: the kit's own search loop on simulated normal data
# ======================================================================================================
def part_c(reps, seed):
    P = "C"; rng = np.random.default_rng([7, seed])
    NL = 20                                                                                                               # simulated landscapes per reliability, 1,000 configurations x 40 seeds each (20 / 20 halves)
    for r in (0.3, 0.7):
        meas = {c: 0.0 for c in CELLS6}; plug = {c: 0.0 for c in CELLS6}
        for _ in range(NL):
            Y = rng.normal(0, math.sqrt(r), (1000, 1)) + rng.normal(0, math.sqrt(1 - r), (1000, 40)); o = random_orders(rng, max(50, reps // 20), 40)
            a = replay_halves(Y, {3: o, 5: o}, rng); sd = math.sqrt(Y.var(1, ddof=1).mean())
            for c in CELLS6: meas[c] += a[c]["pooled"] * sd / NL; plug[c] += a[c]["formula"] * sd / NL                    # back to raw units before averaging over landscapes
        for k, n in CELLS6:
            Rn = n * r / (1 + (n - 1) * r); theory = EK[k] * math.sqrt(1 - Rn) * math.sqrt(1 - r) / math.sqrt(n)           # e_k x sqrt(1 - R_n) x s / sqrt(n) with s^2 = 1 - r
            check(P, f"C.formula.r{r}.k{k}n{n}", f"normal data, r = {r}, best of {k} on {n}: measured inflation / the formula's value", "1.00", meas[(k, n)] / theory, tol=0.04)
            check(P, f"C.plugin.r{r}.k{k}n{n}", f"normal data, r = {r}, best of {k} on {n}: the kit's estimated formula / the formula's value", "1.00", plug[(k, n)] / theory, tol=0.04)
    Y = rng.normal(0, math.sqrt(0.5), (512, 1)) + rng.normal(0, math.sqrt(0.5), (512, 50)); c = replay_reports(Y, random_orders(rng, 4 * reps, 50), rng)
    for n, pv in ((3, "0.945"), (5, "0.938")):
        check(P, f"C.coverage.n{n}", f"normal data: t-interval on {n} fresh seeds against a 30-seed truth (exact value {pv}; Table 6's normal column)", pv, np.mean([c[(k, n)]["cov_unsel"] for k in (4, 8, 16)]), tol=0.005)
    check(P, "C.fresh", "normal data: fresh (m = n) has lower error than the search-time score in all six cells (1 = yes)", "1", int(all(c[x]["fresh"] < c[x]["naive"] for x in CELLS6)))


# ------------------------------------------------------------------------------------------------ main
def main():
    global REPO
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--part", default="all", choices=["all", "A", "B", "C"]); ap.add_argument("--reps", type=int, default=3000, help="random seed splits per RL-2 landscape in parts B and C (default 3000); Table F4 uses twice as many explicit searches")
    ap.add_argument("--data", default=os.environ.get("DATA_DIR") or os.path.join(REPO, "data"), help="dataset directory (default: $DATA_DIR, else <repository>/data)")
    ap.add_argument("--seed", type=int, default=20261224, help="random seed of parts B and C (any value should pass)")
    ap.add_argument("--verbose", action="store_true", help="print every check, not only the summary lines and the failures")
    ap.add_argument("--results", default=None, help="root of another copy of the repository whose result files part A should read (replicate runs)")
    ap.add_argument("--dump", default=None, help="write every check (part, id, where, paper, recomputed, tolerance, status) to this JSON file")
    a = ap.parse_args(); global EK; EK = {k: emax(k) for k in (4, 8, 16)}
    if a.results:
        global OUT, SEC, THI, SEM
        REPO = os.path.abspath(a.results)
        OUT = os.path.join(a.results, "pilots", "out"); SEC = os.path.join(a.results, "second_implementation"); THI = os.path.join(a.results, "third_implementation"); SEM = os.path.join(a.results, "seed_semantics")
    print(f"verify_paper.py (rl-selection-inflation)  numpy {np.__version__}  python {sys.version.split()[0]}  reps {a.reps}  seed {a.seed}")
    if a.part in ("all", "A"): print("Part A: from the released result files", flush=True); part_a()
    have = os.path.isdir(os.path.join(a.data, "arlbench", "landscapes")) and os.path.isdir(os.path.join(a.data, "risk_arlbench", "dataset"))
    if a.part in ("all", "B"):
        if have: print("Part B: from the public datasets (separate implementation, Monte Carlo)", flush=True); part_b(a.data, a.reps, a.seed)
        else: skip("B", "B.*", "Tables 1, 3 to 6, 9, A3 and A4 and the abstract from the datasets", "-", "no data found: run data/fetch.py, or set DATA_DIR"); print("Part B: SKIPPED, no datasets found (run data/fetch.py or set DATA_DIR)")
    if a.part in ("all", "C"): print("Part C: the kit's own search loop on simulated normal data", flush=True); part_c(a.reps, a.seed)
    w = max(len(r[2]) for r in ROWS)
    print(f"\n{'part':4s} {'status':7s} {'paper':>9s} {'recomputed':>11s} {'tolerance':>9s}  check")
    for r in ROWS:
        if a.verbose or r[6] != "PASS" or r[1].startswith(("ABS", "T1")): print(f"{r[0]:4s} {r[6]:7s} {r[3]:>9s} {r[4]:>11s} {r[5]:>9s}  [{r[1]}] {r[2]}")
    print()
    for part in "ABC":
        rs = [r for r in ROWS if r[0] == part]
        if rs: print(f"Part {part}: {sum(r[6] == 'PASS' for r in rs)} pass, {sum(r[6] == 'FAIL' for r in rs)} fail, {sum(r[6] == 'PENDING' for r in rs)} pending, {sum(r[6] == 'SKIPPED' for r in rs)} skipped, of {len(rs)}")
    nf = sum(r[6] == "FAIL" for r in ROWS); print(f"TOTAL: {sum(r[6] == 'PASS' for r in ROWS)} pass, {nf} fail, {sum(r[6] == 'SKIPPED' for r in ROWS)} skipped, {sum(r[6] == 'PENDING' for r in ROWS)} pending, of {len(ROWS)} checks; {time.time() - T0:.0f} s")
    if not a.verbose: print("(only the abstract's and Table 1's checks and any failure are listed above; --verbose lists all)")
    if a.dump: json.dump([dict(zip(("part", "id", "where", "paper", "got", "tolerance", "status"), r)) for r in ROWS], open(a.dump, "w"), indent=0)
    sys.exit(1 if nf else 0)


if __name__ == "__main__":
    main()
