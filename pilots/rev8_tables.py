"""Tables for the consequence-level result, from the saved outputs of rev8_pairs / rev8_null / rev8_default.

Reads pilots/out/rev8_{pairs_rl1,pairs_rl2,pairs_rl1b,null_rl1,null_rl2,default_rl1,default_rl2}.json.
Writes pilots/out/rev8_tables.log (markdown tables) and pilots/out/rev8_tables.json (the same numbers).

Summaries are medians (or means, where said) over environments or landscapes; brackets are 95% percentile bootstrap
intervals with whole environments resampled (4,000 draws, seeded); "2 MCSE" counts use the Monte Carlo standard errors
of the two cells added in quadrature (conservative: the cells share repetitions and are positively correlated).

Run:  python -I pilots/rev8_tables.py
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
import json, sys, warnings
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "pilots")
import rev6_common as c6, rev8_common as c8
warnings.filterwarnings("ignore")

OUT = "pilots/out/rev8_tables"
NAN = float("nan")
MG = c8.MAIN_MARGIN
J = {}                                                     # everything printed, for the JSON


def G(c, a, j=0): return c[a][j] if a in c else NAN
def ld(name): return json.load(open(f"pilots/out/rev8_{name}.json"))
def f3(t, fmt="%.3f"): return (fmt + " [" + fmt + ", " + fmt + "]") % tuple(t) if np.isfinite(t[0]) else "n/a"
def med(v, cl=None): return c8.boot(v, cl) if np.isfinite(np.asarray(v, float)).any() else (NAN, NAN, NAN)
def mean(v, cl=None): return c8.boot(v, cl, stat=np.nanmean) if np.isfinite(np.asarray(v, float)).any() else (NAN, NAN, NAN)
def pc(t): return f3([100 * x for x in t], "%.1f")


def pooled_share(num, den, cl, B=4000, seed=8):
    """sum(num) / sum(den) over units, with whole clusters resampled."""
    num, den, cl = np.asarray(num, float), np.asarray(den, float), np.asarray(cl)
    ok = np.isfinite(num) & np.isfinite(den)
    if not ok.any() or den[ok].sum() <= 0: return (NAN, NAN, NAN)
    num, den, cl = num[ok], den[ok], cl[ok]; uniq = sorted(set(cl)); groups = [np.flatnonzero(cl == u) for u in uniq]; rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(uniq), len(uniq))]); bs.append(num[ix].sum() / den[ix].sum() if den[ix].sum() > 0 else NAN)
    return float(num.sum() / den.sum()), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))


def count2(a, sa, b, sb):
    """(units with a > b by more than 2 MCSE, units with a < b by more than 2 MCSE, units)."""
    a, b = np.asarray(a, float), np.asarray(b, float); s = 2 * np.hypot(sa, sb); ok = np.isfinite(a) & np.isfinite(b)
    return int(((a - b > s) & ok).sum()), int(((b - a > s) & ok).sum()), int(ok.sum())


def col(cells, a, j=0): return np.array([G(c, a, j) for c in cells], float)


# ------------------------------------------------------------------------------------------------ analysis 1
def pairs_symmetric(log, lay, d):
    P = d["pairs"]; envs = sorted(P); N = len(envs); out = {}
    log(f"\n### A1.1 {lay}: equal search sizes, share of comparisons in which the reported ranking is not the true ranking ({N} environments)\n")
    rows = []
    for n in c8.NS:
        for k in c8.KS:
            cs = [P[e]["cells"][f"AB|{k}|{k}|{n}"] for e in envs]; fn, ff, fp, fd = (col(cs, f"flip_{r}") for r in ("naive", "fresh", "pooled", "defl"))
            cf = count2(fn, col(cs, "flip_naive", 1), ff, col(cs, "flip_fresh", 1)); cd = count2(fn, col(cs, "flip_naive", 1), fd, col(cs, "flip_defl", 1))
            o = {"naive": med(fn), "fresh": med(ff), "pooled": med(fp), "defl": med(fd), "naive_mean": mean(fn), "fresh_mean": mean(ff), "pooled_mean": mean(fp), "defl_mean": mean(fd),
                 "naive_minus_fresh": med(fn - ff), "naive_minus_fresh_mean": mean(fn - ff), "naive_minus_defl": med(fn - fd), "naive_minus_defl_mean": mean(fn - fd),
                 "count_naive_vs_fresh": cf, "count_naive_vs_defl": cd, "floor": med(col(cs, "floor")), "max_naive": float(np.nanmax(fn)), "max_mcse": float(np.nanmax(col(cs, "flip_naive", 1)))}
            out[f"{k}|{n}"] = o
            rows.append([f"best of {k}", n, pc(o["naive"]), pc(o["fresh"]), pc(o["pooled"]), pc(o["defl"]), pc(o["naive_minus_fresh"]), f"{cf[0]} / {cf[1]} of {cf[2]}" if cf[2] else "n/a",
                         pc(o["naive_minus_defl"]), f"{cd[0]} / {cd[1]} of {cd[2]}", "%.1f / %.1f / %.1f" % (100 * o["naive_mean"][0], 100 * o["fresh_mean"][0], 100 * o["defl_mean"][0]), "%.1f" % (100 * o["floor"][0])])
    c6.md(log, ["Search (both)", "Seeds", "naive %", "fresh %", "pooled %", "deflated %", "naive - fresh, points", "envs naive worse / better than fresh (2 MCSE)", "naive - deflated, points",
                "envs naive worse / better than deflated", "means: naive / fresh / deflated %", "truth-noise floor %"], rows)

    log(f"\n### A1.2 {lay}: equal search sizes, Welch test at 0.05 on the reported seeds (share of all comparisons, %; median over environments unless said)\n")
    rows = []
    for n in c8.NS[1:]:
        for k in c8.KS:
            cs = [P[e]["cells"][f"AB|{k}|{k}|{n}"] for e in envs]; o = {}
            for r in ("naive", "fresh"):
                sig, wr, bad = col(cs, f"sig_{r}"), col(cs, f"sigwrong_{r}"), col(cs, f"sigbad{MG}_{r}")
                o[r] = {"sig": med(sig), "wrong": med(wr), "wrong_max": float(np.nanmax(wr)) if np.isfinite(wr).any() else NAN, "bad": med(bad), "bad_max": float(np.nanmax(bad)) if np.isfinite(bad).any() else NAN,
                        "wrong_share_of_sig": pooled_share(wr, sig, envs), "bad_share_of_sig": pooled_share(bad, sig, envs), "sig_mean": mean(sig)}
            o["within"] = med(col(cs, f"within{MG}")); out[f"sig|{k}|{n}"] = o; a, b = o["naive"], o["fresh"]
            rows.append([f"best of {k}", n, pc(a["sig"]), "%.2f (max %.2f)" % (100 * a["wrong"][0], 100 * a["wrong_max"]), "%.2f (max %.2f)" % (100 * a["bad"][0], 100 * a["bad_max"]), pc(a["wrong_share_of_sig"]), pc(a["bad_share_of_sig"]),
                         pc(b["sig"]), pc(b["wrong_share_of_sig"]), pc(b["bad_share_of_sig"]), "%.1f" % (100 * o["within"][0])])
    c6.md(log, ["Search (both)", "Seeds", "naive: significant", "naive: significant, wrong direction", f"naive: significant, wrong or true gap < {MG} seed SD", "naive: wrong-direction share of significant results (pooled)",
                "naive: unsupported share of significant results (pooled)", "fresh: significant", "fresh: wrong-direction share", "fresh: unsupported share", f"comparisons with true gap < {MG} seed SD"], rows)

    log(f"\n### A1.3 {lay}: equal search sizes, bias of the reported GAP between the two algorithms (medians over environments)\n")
    rows = []
    for n in c8.NS:
        for k in c8.KS:
            cs = [P[e]["cells"][f"AB|{k}|{k}|{n}"] for e in envs]; ba, bb, ge, dt = col(cs, "infl_a"), col(cs, "infl_b"), col(cs, "gaperr_naive"), col(cs, "d_true")
            sp = np.array([P[e]["s_pool_pair"] for e in envs]); st = np.array([P[e]["s_top_pair"] for e in envs]); mb = (ba + bb) / 2
            spa = np.array([P[e]["units_A"]["s_pool"] for e in envs]); spb = np.array([P[e]["units_B"]["s_pool"] for e in envs])
            o = {"abs_pool": med(np.abs(ge) / sp), "abs_top": med(np.abs(ge) / st), "abs_se": med(np.abs(col(cs, "gaperr_in_se_naive"))), "residual_share": med(np.abs(ge) / mb),
                 "single_pool": med((ba / spa + bb / spb) / 2), "favours_true_leader": int((np.sign(dt) * ge > 2 * col(cs, "gaperr_naive", 1)).sum()), "against_true_leader": int((np.sign(dt) * ge < -2 * col(cs, "gaperr_naive", 1)).sum()),
                 "true_gap_top": med(np.abs(dt) / st), "over1se": med(np.maximum(col(cs, "over1se_naive"), 0))}
            out[f"gap|{k}|{n}"] = o
            rows.append([f"best of {k}", n, "%.2f" % o["single_pool"][0], f3(o["abs_pool"], "%.2f"), f3(o["abs_top"], "%.2f"), f3(o["abs_se"], "%.2f") if n > 1 else "n/a", f3(o["residual_share"], "%.2f"),
                         f"{o['favours_true_leader']} / {o['against_true_leader']} of {N}", f3(o["true_gap_top"], "%.2f")])
    c6.md(log, ["Search (both)", "Seeds", "inflation of one score, pooled seed SDs (mean of the two algorithms)", "abs. gap bias, pooled seed SDs", "abs. gap bias, top-quarter seed SDs", "abs. gap bias, standard errors of the reported gap",
                "abs. gap bias / mean inflation of the two scores (1 = no cancellation)", "envs where the bias favours / disfavours the truly better algorithm (2 MCSE)", "abs. true gap, top-quarter seed SDs"], rows)

    k, n = 16, 3; log(f"\n### A1.4 {lay}: per environment, both best of {k} on {n} seeds\n"); rows = []
    for e in envs:
        p = P[e]; c = p["cells"][f"AB|{k}|{k}|{n}"]; st = p["s_top_pair"]
        rows.append([e, f"{p['algA']} v {p['algB']}", "%+.2f" % (G(c, "d_true") / st), "%+.2f" % (G(c, "gaperr_naive") / st), "%.1f" % (100 * G(c, "flip_naive")), "%.1f" % (100 * G(c, "flip_fresh")), "%.1f" % (100 * G(c, "flip_pooled")),
                     "%.1f" % (100 * G(c, "flip_defl")), "%.1f" % (100 * G(c, "floor")), "%.1f" % (100 * G(c, "sig_naive")), "%.2f" % (100 * G(c, "sigwrong_naive")), "%.1f" % (100 * G(c, f"within{MG}"))])
    c6.md(log, ["Environment", "A v B", "true gap A - B, top-quarter seed SDs", "bias of the reported gap", "wrong ranking: naive %", "fresh %", "pooled %", "deflated %", "floor %", "naive significant %", "significant and wrong %", f"true gap < {MG} seed SD %"], rows)
    return out


def pairs_asymmetric(log, lay, d):
    P = d["pairs"]; envs = sorted(P); out = {}
    log(f"\n### A1.5 {lay}: unequal search sizes; the favoured algorithm is tuned more than the baseline, same seeds per configuration ({2 * len(envs)} scenarios: each algorithm of each environment favoured in turn)\n")
    rows = []
    for k1, k2 in ((16, 4), (8, 4), (16, 8)):
        for n in c8.NS:
            sc = [(e, o) for e in envs for o in ("AB", "BA")]; cl = [e for e, o in sc]; cs = [P[e]["cells"][f"{o}|{k1}|{k2}|{n}"] for e, o in sc]
            st = np.array([P[e]["s_top_pair"] for e in cl]); sp = np.array([P[e]["s_pool_pair"] for e in cl]); ge, dn, dt = col(cs, "gaperr_naive"), col(cs, "d_naive"), col(cs, "d_true")
            pos = dn > 0; share = np.where(pos, ge / np.where(pos, dn, 1), NAN)
            o = {"excess_top": med(ge / st, cl), "excess_pool": med(ge / sp, cl), "excess_se": med(col(cs, "gaperr_in_se_naive"), cl), "n_pos": int((ge > 2 * col(cs, "gaperr_naive", 1)).sum()), "n_neg": int((ge < -2 * col(cs, "gaperr_naive", 1)).sum()), "n": len(cs),
                 "win_naive": mean(col(cs, "win_naive"), cl), "win_true": mean(col(cs, "win_true"), cl), "win_fresh": mean(col(cs, "win_fresh"), cl), "win_defl": mean(col(cs, "win_defl"), cl),
                 "falsewin_naive": mean(col(cs, "falsewin_naive"), cl), "falsewin_fresh": mean(col(cs, "falsewin_fresh"), cl), "falsewin_defl": mean(col(cs, "falsewin_defl"), cl), "falseloss_naive": mean(col(cs, "falseloss_naive"), cl),
                 "falsewin_naive_med": med(col(cs, "falsewin_naive"), cl), "falsewin_fresh_med": med(col(cs, "falsewin_fresh"), cl),
                 "n_rep_pos": int(pos.sum()), "share_med": med(share, cl), "n_share_half": int((share > 0.5).sum()), "n_rep_pos_true_nonpos": int((pos & (dt <= 0)).sum()),
                 "sigA_naive": mean(col(cs, "sigA_naive"), cl), "sigA_fresh": mean(col(cs, "sigA_fresh"), cl),
                 "sigAbad_share_naive": pooled_share(col(cs, f"sigAbad{MG}_naive"), col(cs, "sigA_naive"), cl), "sigAbad_share_fresh": pooled_share(col(cs, f"sigAbad{MG}_fresh"), col(cs, "sigA_fresh"), cl),
                 "sigAbad_naive": mean(col(cs, f"sigAbad{MG}_naive"), cl), "sigAbad_fresh": mean(col(cs, f"sigAbad{MG}_fresh"), cl)}
            out[f"{k1}|{k2}|{n}"] = o
            rows.append([f"{k1} v {k2}", n, f3(o["excess_top"], "%.2f"), f3(o["excess_pool"], "%.2f"), f3(o["excess_se"], "%.2f") if n > 1 else "n/a", f"{o['n_pos']} / {o['n_neg']} of {o['n']}",
                         pc(o["win_naive"]), pc(o["win_true"]), pc(o["win_fresh"]), pc(o["falsewin_naive"]), pc(o["falsewin_fresh"]),
                         f"{o['n_rep_pos']}; " + f3(o["share_med"], "%.2f") + f"; {o['n_share_half']}; {o['n_rep_pos_true_nonpos']}",
                         pc(o["sigA_naive"]) if n > 1 else "n/a", pc(o["sigAbad_share_naive"]) if n > 1 else "n/a", pc(o["sigAbad_share_fresh"]) if n > 1 else "n/a"])
    c6.md(log, ["Favoured v baseline", "Seeds", "excess of the reported advantage (bias of the gap), top-quarter seed SDs, median", "same, pooled seed SDs", "same, standard errors of the reported gap", "scenarios with positive / negative excess (2 MCSE)",
                "favoured reported ahead %, mean", "favoured truly ahead %, mean", "favoured ahead on fresh seeds %, mean", "reported ahead but truly behind %, mean (naive)", "same (fresh)",
                "scenarios with a positive mean reported advantage; median share of it that is inflation; scenarios with share > 0.5; scenarios where the true mean advantage is <= 0",
                "significant in favour of the favoured %, mean (naive)", f"of those, truly behind or within {MG} seed SD %, pooled (naive)", "same (fresh)"], rows)
    return out


# ------------------------------------------------------------------------------------------------ analysis 2
def null(log, coll, d):
    Ls = d["landscapes"]; names = sorted(Ls); cl = [Ls[x]["env"] for x in names]; N = len(names); out = {}
    sp = np.array([Ls[x]["units"]["s_pool"] for x in names]); st = np.array([Ls[x]["units"]["s_top"] for x in names])
    log(f"\n### A2.1 {coll}: the same algorithm against itself, EQUAL search sizes ({N} landscapes; any 'significant difference' is between two runs of one procedure)\n")
    rows = []
    for n in c8.NS:
        for k in c8.KS:
            cs = [Ls[x]["cells"][f"{k}|{k}|{n}"] for x in names]; sn, sf = col(cs, "sig_naive"), col(cs, "sig_fresh")
            o = {"sig_naive": med(sn, cl), "sig_fresh": med(sf, cl), "sig_naive_q": c6.q3(sn) if n > 1 else [NAN] * 3, "sig_naive_max": float(np.nanmax(sn)) if n > 1 else NAN, "n_above_5": int((sn - 2 * col(cs, "sig_naive", 1) > 0.05).sum()),
                 "n_above_5_fresh": int((sf - 2 * col(cs, "sig_fresh", 1) > 0.05).sum()), "count_naive_vs_fresh": count2(sn, col(cs, "sig_naive", 1), sf, col(cs, "sig_fresh", 1)),
                 "flip_naive": med(col(cs, "flip_naive"), cl), "flip_fresh": med(col(cs, "flip_fresh"), cl), "sigwrong_naive": med(col(cs, "sigwrong_naive"), cl), "sigbad_naive": med(col(cs, f"sigbad{MG}_naive"), cl),
                 "over1se": med(col(cs, "over1se_naive"), cl), "absd_true_top": med(col(cs, "absd_true") / st, cl)}
            out[f"{k}|{k}|{n}"] = o
            if n > 1:
                rows.append([f"{k} v {k}", n, pc(o["sig_naive"]), "%.1f to %.1f" % (100 * o["sig_naive_q"][1], 100 * o["sig_naive_q"][2]), "%.1f" % (100 * o["sig_naive_max"]), f"{o['n_above_5']} of {N}", pc(o["sig_fresh"]),
                             f"{o['n_above_5_fresh']} of {N}" if np.isfinite(o["sig_fresh"][0]) else "n/a", "%d / %d of %d" % o["count_naive_vs_fresh"] if o["count_naive_vs_fresh"][2] else "n/a",
                             "%.2f" % (100 * o["sigwrong_naive"][0]), pc(o["flip_naive"]), pc(o["flip_fresh"]), f3(o["absd_true_top"], "%.2f")])
    c6.md(log, ["Searches", "Seeds", "naive: significant %, median", "quartiles", "max", "landscapes above 5% (2 MCSE)", "fresh: significant %, median", "fresh: landscapes above 5%", "landscapes naive above / below fresh (2 MCSE)",
                "naive: significant and wrong direction %", "wrong ranking, naive %", "wrong ranking, fresh %", "mean abs. true gap between the two winners, top-quarter seed SDs"], rows)

    log(f"\n### A2.2 {coll}: the same algorithm against itself, the first search LARGER ({N} landscapes; medians over landscapes)\n")
    rows = []
    for k1, k2 in ((16, 4), (8, 4), (16, 8)):
        for n in c8.NS:
            cs = [Ls[x]["cells"][f"{k1}|{k2}|{n}"] for x in names]; ge, dn, dt = col(cs, "gaperr_naive"), col(cs, "d_naive"), col(cs, "d_true"); share = ge / dn
            o = {"rep_pool": med(dn / sp, cl), "true_pool": med(dt / sp, cl), "excess_pool": med(ge / sp, cl), "excess_top": med(ge / st, cl), "excess_se": med(col(cs, "gaperr_in_se_naive"), cl),
                 "share": med(share, cl), "share_q": c6.q3(share), "n_share_half": int((share > 0.5).sum()), "n_share_quarter": int((share > 0.25).sum()), "n_excess_pos": int((ge > 2 * col(cs, "gaperr_naive", 1)).sum()),
                 "n_excess_neg": int((ge < -2 * col(cs, "gaperr_naive", 1)).sum()), "n_true_nonpos": int((dt <= 2 * col(cs, "d_true", 1)).sum()),
                 "win_naive": med(col(cs, "win_naive"), cl), "win_true": med(col(cs, "win_true"), cl), "win_fresh": med(col(cs, "win_fresh"), cl), "over": med(col(cs, "over_naive"), cl), "over1se": med(col(cs, "over1se_naive"), cl),
                 "falsewin_naive": med(col(cs, "falsewin_naive"), cl), "falsewin_fresh": med(col(cs, "falsewin_fresh"), cl),
                 "sigA_naive": med(col(cs, "sigA_naive"), cl), "sigA_fresh": med(col(cs, "sigA_fresh"), cl), "sigAbad_naive": med(col(cs, f"sigAbad{MG}_naive"), cl), "sigAbad_fresh": med(col(cs, f"sigAbad{MG}_fresh"), cl),
                 "sigAbad_share_naive": pooled_share(col(cs, f"sigAbad{MG}_naive"), col(cs, "sigA_naive"), cl), "sigAbad_share_fresh": pooled_share(col(cs, f"sigAbad{MG}_fresh"), col(cs, "sigA_fresh"), cl)}
            out[f"{k1}|{k2}|{n}"] = o
            rows.append([f"{k1} v {k2}", n, f3(o["rep_pool"], "%.2f"), f3(o["true_pool"], "%.2f"), f3(o["excess_pool"], "%.2f"), f3(o["excess_se"], "%.2f") if n > 1 else "n/a", f3(o["share"], "%.2f"),
                         "%.2f to %.2f" % tuple(o["share_q"][1:]), f"{o['n_share_half']} of {N}", f"{o['n_excess_pos']} / {o['n_excess_neg']} of {N}", "%.1f (%.1f)" % (100 * o["win_naive"][0], 100 * k1 / (k1 + k2)), pc(o["win_true"]),
                         pc(o["over"]), pc(o["over1se"]) if n > 1 else "n/a", pc(o["falsewin_naive"]), pc(o["falsewin_fresh"]),
                         pc(o["sigA_naive"]) if n > 1 else "n/a", pc(o["sigA_fresh"]) if n > 1 else "n/a", pc(o["sigAbad_share_naive"]) if n > 1 else "n/a", pc(o["sigAbad_share_fresh"]) if n > 1 else "n/a"])
    c6.md(log, ["Searches", "Seeds", "reported gap, pooled seed SDs", "true gap (gain from searching more)", "excess = inflation left in the gap", "excess, standard errors of the reported gap", "share of the reported gap that is inflation",
                "quartiles", "landscapes with share > 0.5", "landscapes with positive / negative excess (2 MCSE)", "larger search reported ahead % (k1 / (k1 + k2))", "larger search truly ahead %", "reported gap above true gap %",
                "above by more than one standard error %", "reported ahead, truly behind % (naive)", "same (fresh)", "significant for the larger search % (naive)", "same (fresh)",
                f"of those, truly behind or within {MG} seed SD %, pooled (naive)", "same (fresh)"], rows)
    return out


# ------------------------------------------------------------------------------------------------ analysis 3
def default(log, coll, d):
    Ls = d["landscapes"]; names = sorted(Ls); cl = [Ls[x]["env"] for x in names]; N = len(names); out = {}
    sp = np.array([Ls[x]["units"]["s_pool"] for x in names]); nr = np.array([Ls[x]["near_rank"][0] for x in names])
    out["near_rank"] = {"median": float(np.median(nr)), "q": c6.q3(nr), "below_half": int((nr < 0.5).sum()), "top_tenth": int((nr >= 0.9).sum()), "n": N,
                        "dist_near_median": float(np.median([Ls[x]["near_dist"][0] for x in names])), "dist_all_median": float(np.median([Ls[x]["dist_median"] for x in names]))}
    log(f"\n### A3 {coll}: tuned against a default ({N} landscapes). Percentile rank of the nearest-to-defaults configuration: median {out['near_rank']['median']:.2f}, quartiles {out['near_rank']['q'][1]:.2f} to {out['near_rank']['q'][2]:.2f}; "
        f"below the median configuration in {out['near_rank']['below_half']} of {N} landscapes, in the top tenth in {out['near_rank']['top_tenth']}; its scaled distance to the defaults is {out['near_rank']['dist_near_median']:.2f} (median configuration: {out['near_rank']['dist_all_median']:.2f})\n")
    rows = []
    for a, lab in (("q50", "45th-55th percentile"), ("q75", "70th-80th"), ("q90", "85th-95th"), ("near", "nearest to defaults*"), ("near5", "one of 5 nearest*")):
        for n in c8.NS:
            for k in c8.KS:
                cs = [Ls[x]["cells"][f"{a}|{k}|{n}"] for x in names]; ge, dn, dt = col(cs, "gaperr_naive"), col(cs, "d_naive"), col(cs, "d_true"); pos = dn > 0; share = np.where(pos, ge / np.where(pos, dn, 1), NAN)
                o = {"rep_pool": med(dn / sp, cl), "true_pool": med(dt / sp, cl), "infl_pool": med(ge / sp, cl), "infl_se": med(col(cs, "gaperr_in_se_naive"), cl), "n_rep_pos": int(pos.sum()), "share": med(share, cl),
                     "share_q": c6.q3(share), "n_share_half": int((share > 0.5).sum()), "n_true_nonpos": int((pos & (dt <= 0)).sum()), "resid_vs_infl": med(ge / col(cs, "infl_a"), cl),
                     "win_naive": med(col(cs, "win_naive"), cl), "win_true": med(col(cs, "win_true"), cl), "win_fresh": med(col(cs, "win_fresh"), cl),
                     "falsewin_naive": med(col(cs, "falsewin_naive"), cl), "falsewin_fresh": med(col(cs, "falsewin_fresh"), cl), "falsewin_naive_mean": mean(col(cs, "falsewin_naive"), cl), "falsewin_fresh_mean": mean(col(cs, "falsewin_fresh"), cl),
                     "sigA_naive": med(col(cs, "sigA_naive"), cl), "sigA_fresh": med(col(cs, "sigA_fresh"), cl),
                     "sigAbad_share_naive": pooled_share(col(cs, f"sigAbad{MG}_naive"), col(cs, "sigA_naive"), cl), "sigAbad_share_fresh": pooled_share(col(cs, f"sigAbad{MG}_fresh"), col(cs, "sigA_fresh"), cl)}
                out[f"{a}|{k}|{n}"] = o
                if n == 1 or a == "near5": continue
                rows.append([lab, f"best of {k}", n, f3(o["rep_pool"], "%.2f"), f3(o["true_pool"], "%.2f"), f3(o["infl_pool"], "%.2f"), f3(o["infl_se"], "%.2f"), f"{o['n_rep_pos']} of {N}", f3(o["share"], "%.2f"), "%.2f to %.2f" % tuple(o["share_q"][1:]),
                             f"{o['n_share_half']}", f"{o['n_true_nonpos']}", pc(o["win_naive"]), pc(o["win_true"]), pc(o["falsewin_naive"]), pc(o["falsewin_fresh"]), pc(o["sigA_naive"]), pc(o["sigAbad_share_naive"]), pc(o["sigAbad_share_fresh"])])
    c6.md(log, ["Default", "Search", "Seeds", "reported improvement, pooled seed SDs", "true improvement", "inflation in the improvement", "inflation, standard errors of the reported improvement", "landscapes with a positive mean reported improvement",
                "share of the reported improvement that is inflation (median of those)", "quartiles", "landscapes with share > 0.5", "landscapes where the true mean improvement is <= 0", "tuned reported ahead %", "tuned truly ahead %",
                "reported ahead, truly behind % (naive)", "same (fresh)", "significant improvement % (naive)", f"of those, truly behind or within {MG} seed SD %, pooled (naive)", "same (fresh)"], rows)
    log("\n\\* defaults written from memory, not checked against any documentation (see rev8_default.py).")
    return out


def main():
    log = c6.Log(OUT + ".log")
    log("# rev8 tables: does selection inflation change a conclusion?\n")
    log(f"Margin for 'practically equal': |true difference| < {MG} top-quarter seed SDs of the pair (root mean square of the two landscapes'). Significance: Welch, two-sided, 0.05.")
    for lay in ("rl2", "rl1", "rl1b"):
        d = ld("pairs_" + lay); log(f"\n## Analysis 1, layout {d['layout']} (R = {d['R']}; {d['npool']} non-truth seeds)")
        J["pairs_sym_" + lay] = pairs_symmetric(log, d["layout"], d); J["pairs_asym_" + lay] = pairs_asymmetric(log, d["layout"], d)
    for lay in ("rl2", "rl1"):
        d = ld("null_" + lay); log(f"\n## Analysis 2, {d['coll']} (R = {d['R']})"); J["null_" + lay] = null(log, d["coll"], d)
    for lay in ("rl2", "rl1"):
        d = ld("default_" + lay); log(f"\n## Analysis 3, {d['coll']} (R = {d['R']})"); J["default_" + lay] = default(log, d["coll"], d)
    json.dump(c6.jsonable(J), open(OUT + ".json", "w"))
    log(f"\nwrote {OUT}.json")


if __name__ == "__main__":
    main()
