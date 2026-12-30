"""The ranges of the rev8 results, read from pilots/out/rev8_tables.json and the
per-cell outputs.

The "small-search slice" is the paper's: k in {4, 8, 16}, n in {3, 5}. Ranges are over those six cells (or the three
cells of one n where said) of the medians / means / pooled shares in rev8_tables.json.

Run:  python -I pilots/rev8_digest.py      (after rev8_tables.py)
Writes pilots/out/rev8_digest.log.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import json, sys
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6

T = json.load(open("pilots/out/rev8_tables.json")); KS = (4, 8, 16); SL = [(k, n) for n in (3, 5) for k in KS]
log = c6.Log("pilots/out/rev8_digest.log")


def rng(vals, scale=100, fmt="%.1f"):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float) * scale
    return (fmt + " to " + fmt) % (v.min(), v.max()) if v.size else "n/a"


def mcse(name, sub, keys):
    """Largest Monte Carlo standard error of the named statistics over all cells of a per-cell output."""
    d = json.load(open(f"pilots/out/rev8_{name}.json"))[sub]; m = 0.0
    for u in d.values():
        for c in u["cells"].values():
            for a in keys:
                if a in c and np.isfinite(c[a][1]): m = max(m, c[a][1])
    return m


log("# rev8 digest (percent unless a unit is named; 'slice' = best of 4, 8, 16 on 3 or 5 seeds)\n")
for lay in ("rl2", "rl1", "rl1b"):
    S = T["pairs_sym_" + lay]; A = T["pairs_asym_" + lay]; log(f"## Analysis 1, {lay}")
    g = lambda a, j=0, cells=SL: [S[f"{k}|{n}"][a][j] for k, n in cells]
    log("equal sizes, wrong ranking, median over environments: naive", rng(g("naive")), "| fresh", rng(g("fresh")), "| pooled", rng(g("pooled")), "| deflated", rng(g("defl")))
    log("   means over environments: naive", rng(g("naive_mean")), "| fresh", rng(g("fresh_mean")), "| pooled", rng(g("pooled_mean")))
    log("   naive minus fresh, points: median", rng(g("naive_minus_fresh")), "| mean", rng(g("naive_minus_fresh_mean")), "| mean, 95% interval ends", rng(g("naive_minus_fresh_mean", 1)), "and", rng(g("naive_minus_fresh_mean", 2)))
    log("   environments naive worse / better than fresh by 2 MCSE:", [tuple(S[f"{k}|{n}"]["count_naive_vs_fresh"]) for k, n in SL])
    log("   largest single-environment naive wrong-ranking share:", rng([S[f"{k}|{n}"]["max_naive"] for k, n in SL]), "| truth-noise floor (two halves of the truth seeds disagree), median:", rng(g("floor")))
    q = lambda r, a, j=0: [S[f"sig|{k}|{n}"][r][a][j] if isinstance(S[f"sig|{k}|{n}"][r][a], list) else S[f"sig|{k}|{n}"][r][a] for k, n in SL]
    for r in ("naive", "fresh"):
        log(f"   Welch on {r} seeds: significant, median", rng(q(r, "sig")), "| significant and wrong direction, median", rng(q(r, "wrong"), fmt="%.2f"), "max over environments", rng(q(r, "wrong_max"), fmt="%.2f"),
            "| wrong-direction share of significant results (pooled)", rng(q(r, "wrong_share_of_sig")), "| unsupported share (wrong or true gap < 0.25 seed SD)", rng(q(r, "bad_share_of_sig")))
    h = lambda a, j=0: [S[f"gap|{k}|{n}"][a][j] for k, n in SL]
    log("   gap bias, absolute, median: pooled seed SDs", rng(h("abs_pool"), 1, "%.2f"), "| top-quarter seed SDs", rng(h("abs_top"), 1, "%.2f"), "| standard errors of the reported gap", rng(h("abs_se"), 1, "%.2f"),
        "| relative to the mean inflation of the two scores", rng(h("residual_share"), 1, "%.2f"), "| one score's inflation, pooled seed SDs", rng(h("single_pool"), 1, "%.2f"))
    log("   environments where the gap bias favours / disfavours the truly better algorithm:", [(S[f"gap|{k}|{n}"]["favours_true_leader"], S[f"gap|{k}|{n}"]["against_true_leader"]) for k, n in SL],
        "| abs. true gap, top-quarter seed SDs, median", rng(h("true_gap_top"), 1, "%.2f"))
    for k1, k2 in ((16, 4), (8, 4), (16, 8)):
        for n in (1, 3, 5):
            o = A[f"{k1}|{k2}|{n}"]
            log(f"   unequal {k1} v {k2}, n = {n}: excess top-quarter SDs {c6.fci(o['excess_top'])}, pooled {c6.fci(o['excess_pool'])}, SE of gap {c6.fci(o['excess_se']) if n > 1 else 'n/a'}; positive / negative {o['n_pos']} / {o['n_neg']} of {o['n']}; "
                f"favoured reported ahead {100 * o['win_naive'][0]:.1f}, truly {100 * o['win_true'][0]:.1f}, fresh {100 * o['win_fresh'][0]:.1f}, deflated {100 * o['win_defl'][0]:.1f}; reported ahead but truly behind: naive {100 * o['falsewin_naive'][0]:.1f}, fresh {100 * o['falsewin_fresh'][0]:.1f}; "
                f"significant for favoured {100 * o['sigA_naive'][0]:.1f}, unsupported share naive {100 * o['sigAbad_share_naive'][0]:.1f} fresh {100 * o['sigAbad_share_fresh'][0]:.1f}")
    log("")
for lay in ("rl2", "rl1"):
    Nn = T["null_" + lay]; log(f"## Analysis 2, {lay}")
    for n in (3, 5):
        log(f"equal sizes, n = {n}: naive significant, median", rng([Nn[f"{k}|{k}|{n}"]["sig_naive"][0] for k in KS]), "| max over landscapes", rng([Nn[f"{k}|{k}|{n}"]["sig_naive_max"] for k in KS]),
            "| landscapes above 5%:", [Nn[f"{k}|{k}|{n}"]["n_above_5"] for k in KS], "| fresh significant, median", rng([Nn[f"{k}|{k}|{n}"]["sig_fresh"][0] for k in KS]),
            "| landscapes naive above / below fresh:", [tuple(Nn[f"{k}|{k}|{n}"]["count_naive_vs_fresh"]) for k in KS], "| significant and wrong direction", rng([Nn[f"{k}|{k}|{n}"]["sigwrong_naive"][0] for k in KS], fmt="%.2f"))
    for k1, k2 in ((16, 4), (8, 4), (16, 8)):
        for n in (1, 3, 5):
            o = Nn[f"{k1}|{k2}|{n}"]
            log(f"   {k1} v {k2}, n = {n}: reported gap {o['rep_pool'][0]:.2f}, true {o['true_pool'][0]:.2f}, excess {c6.fci(o['excess_pool'])} pooled SDs = {c6.fci(o['excess_se']) if n > 1 else 'n/a'} SE; inflation share {c6.fci(o['share'])}, above half in {o['n_share_half']}; "
                f"reported ahead {100 * o['win_naive'][0]:.1f}, truly {100 * o['win_true'][0]:.1f}; gap overstated in {100 * o['over'][0]:.1f}, by more than one SE {100 * o['over1se'][0]:.1f}; reported ahead but truly behind naive {100 * o['falsewin_naive'][0]:.1f} fresh {100 * o['falsewin_fresh'][0]:.1f}; "
                f"significant for larger: naive {100 * o['sigA_naive'][0]:.1f} fresh {100 * o['sigA_fresh'][0]:.1f}; unsupported share naive {100 * o['sigAbad_share_naive'][0]:.1f} fresh {100 * o['sigAbad_share_fresh'][0]:.1f}")
    log("")
for lay in ("rl2", "rl1"):
    D = T["default_" + lay]; log(f"## Analysis 3, {lay}; nearest-to-defaults rank: {D['near_rank']}")
    for a in ("q50", "q75", "q90", "near", "near5"):
        g = lambda b, j=0, cells=SL: [D[f"{a}|{k}|{n}"][b][j] for k, n in cells]
        log(f"{a}: share of the reported improvement that is inflation, median over landscapes with a positive reported improvement", rng(g("share"), 1, "%.2f"), "| landscapes with a positive reported improvement:", [D[f"{a}|{k}|{n}"]["n_rep_pos"] for k, n in SL],
            "| with share > 0.5:", [D[f"{a}|{k}|{n}"]["n_share_half"] for k, n in SL], "| true mean improvement <= 0 though reported > 0:", [D[f"{a}|{k}|{n}"]["n_true_nonpos"] for k, n in SL])
        log("   inflation in the improvement relative to the winner's own inflation (1 = nothing cancels), median", rng(g("resid_vs_infl"), 1, "%.3f"), "| inflation, SE of the reported improvement", rng(g("infl_se"), 1, "%.2f"))
        log("   tuned reported ahead", rng(g("win_naive")), "| truly ahead", rng(g("win_true")), "| reported ahead but truly behind: naive", rng(g("falsewin_naive")), "fresh", rng(g("falsewin_fresh")),
            "| significant improvement", rng(g("sigA_naive")), "| unsupported share of those: naive", rng(g("sigAbad_share_naive")), "fresh", rng(g("sigAbad_share_fresh")))
    log("")
log("## Monte Carlo standard errors (largest over all cells and units)")
for name, sub in (("pairs_rl2", "pairs"), ("pairs_rl1", "pairs"), ("pairs_rl1b", "pairs"), ("null_rl2", "landscapes"), ("null_rl1", "landscapes"), ("default_rl2", "landscapes"), ("default_rl1", "landscapes")):
    log(f"{name}: shares (flip, win, sig, falsewin) {100 * mcse(name, sub, ['flip_naive', 'flip_fresh', 'flip_pooled', 'flip_defl', 'win_naive', 'win_true', 'sig_naive', 'sig_fresh', 'falsewin_naive', 'falsewin_fresh', 'sigA_naive']):.2f} points; "
        f"small shares (sigwrong, sigbad) {100 * mcse(name, sub, ['sigwrong_naive', 'sigwrong_fresh', 'sigbad0.25_naive', 'sigAbad0.25_naive', 'sigAbad0.25_fresh']):.3f} points")
ckp = "pilots/out/rev8_check.json"; ck = json.load(open(ckp if _os.path.exists(ckp) else "pilots/out/not_cited/rev8_check.json")); log(f"\nrev8_check: R = {ck['R']}, largest |z| against the main implementation {ck['worst_abs_z']:.2f}")

# ---- sensitivity: RL-2 without brax_fast (returns there are discrete: a floor of 0 and a ceiling of 66,867.055 hold most runs)
P = json.load(open("pilots/out/rev8_pairs_rl2.json"))["pairs"]; G = lambda c, a: c[a][0] if a in c else float("nan")
log("\n## Sensitivity: Analysis 1 on RL-2 without the environment brax_fast (8 environments)")
for drop in ((), ("brax_fast",)):
    envs = [e for e in sorted(P) if e not in drop]; lab = "all 9" if not drop else "without brax_fast"
    fn = np.array([[G(P[e]["cells"][f"AB|{k}|{k}|{n}"], "flip_naive") for e in envs] for k, n in SL]); ff = np.array([[G(P[e]["cells"][f"AB|{k}|{k}|{n}"], "flip_fresh") for e in envs] for k, n in SL])
    log(f"{lab}: equal sizes, wrong ranking: naive median", rng(np.median(fn, 1)), "mean", rng(fn.mean(1)), "| fresh median", rng(np.median(ff, 1)), "mean", rng(ff.mean(1)), "| mean naive minus fresh, points", rng((fn - ff).mean(1)))
    for n in (3, 5):
        cs = [P[e]["cells"][f"{o}|16|4|{n}"] for e in envs for o in ("AB", "BA")]; m = lambda a: 100 * float(np.mean([G(c, a) for c in cs]))
        log(f"   16 v 4, n = {n}: favoured reported ahead {m('win_naive'):.1f}, truly {m('win_true'):.1f}, fresh {m('win_fresh'):.1f}; reported ahead but truly behind: naive {m('falsewin_naive'):.1f}, fresh {m('falsewin_fresh'):.1f}")
Y = {n: y for n, e, y in c6.load("RL-2")}
for nm in ("ppo_brax_fast", "sac_brax_fast"):
    y = Y[nm]; log(f"{nm}: share of runs exactly at the minimum {100 * (y == y.min()).mean():.1f}%, exactly at the maximum {100 * (y == y.max()).mean():.1f}%, distinct values {len(np.unique(y))} of {y.size} runs")

# ---- the kernel against the paper's Table 2 (median inflation of one winner, pooled seed SDs), from the null runs
PAPER_T2 = {"rl1": {(4, 3): 0.16, (4, 5): 0.09, (8, 3): 0.23, (8, 5): 0.15, (16, 1): 0.86, (16, 3): 0.35, (16, 5): 0.23},
            "rl2": {(4, 3): 0.23, (4, 5): 0.16, (8, 3): 0.39, (8, 5): 0.27, (16, 1): 1.04, (16, 3): 0.54, (16, 5): 0.34}}       # typed from an early draft of the paper, Table 2
log("\n## Kernel against Table 2 of an early draft of the paper (measured column): median over landscapes of one winner's inflation, pooled seed SDs")
worst = 0.0
for lay in ("rl1", "rl2"):
    Ls = json.load(open(f"pilots/out/rev8_null_{lay}.json"))["landscapes"]; parts = []
    for (k, n), ref in PAPER_T2[lay].items():
        m = float(np.median([u["cells"][f"{k}|{k}|{n}"]["infl_a"][0] / u["units"]["s_pool"] for u in Ls.values()])); worst = max(worst, abs(m - ref)); parts.append(f"best of {k} on {n}: {m:.3f} (paper {ref:.2f})")
    log(f"{lay}: " + "; ".join(parts))
log(f"largest absolute difference: {worst:.3f}")
log("\n## Equal search sizes, one algorithm against itself: reported gap above the true gap by more than one standard error, % (median over landscapes)")
for lay in ("rl2", "rl1"):
    log(lay, {f"{k} v {k}, n = {n}": round(100 * T["null_" + lay][f"{k}|{k}|{n}"]["over1se"][0], 1) for n in (3, 5) for k in KS})
