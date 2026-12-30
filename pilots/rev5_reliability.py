"""What the top-quarter reliability figures of Section 3.1 mean.

Loaders and preprocessing are taken from the existing scripts: imported where the script
has a __main__ guard (arl_v2, rl2_files, hporl_v3), and otherwise by compiling only the named functions out of the
script's source (reliability_curve.clip, topq_crossfit.icc, arl_rep50.load, taskset_full.load), because importing
those scripts would rerun them and overwrite their outputs.

A1  Range-restriction baseline. Per landscape: reliability (one-way intraclass correlation of one run, the original
    estimator) over all configurations; observed top-quarter reliability with the original two estimators
    ("same" = quarter chosen by the mean over all seeds and measured on those seeds; "cross" = quarter chosen on
    nP seeds and measured on the others); and what each would be if seed noise were homoscedastic:
      (i)  Gaussian, analytic: true means normal, noise normal with one variance; the top quarter keeps
           kappa = 0.2416 of the between-configuration variance.  oracle = kappa r / (kappa r + 1 - r).
           The same model also gives the large-pool expectation of each estimator (formulas in gauss_expected).
      (ii) nonparametric in the means, simulated: true means = the landscape's own configuration means shrunk
           toward their average so that their variance equals the estimated between-configuration variance;
           noise normal with the pooled within-configuration variance; same number of configurations and seeds;
           the same two estimators. A Gaussian-means simulation of the same size checks the analytic formulas at
           finite pool size.
    What is left (observed minus expected) is then split with the cross-fit pool: within-configuration variance of
    the selected quarter against that of all configurations, both on the seeds not used for selection.
A2  Direction of the two estimators. RL-2 (50 seeds): reference = top quarter by all 50 seeds, reliability on those
    seeds (a 25/25 and the original 20/30 cross-fit are reported next to it); both estimators recomputed on random
    subsets of 5 and 10 seeds. SL: why "same" exceeds "cross" (within-variance of the two pools; no clipping,
    tighter clipping, pooled ranks; ties).
A3  RL against SL at matched reliability, with a rank-based reliability (split-half Spearman stepped down to one
    run with the Spearman-Brown formula; and the mean Spearman between two single runs) in place of the ICC.

Run:  python -I pilots/rev5_reliability.py
Writes pilots/out/rev5_reliability.json and pilots/out/rev5_reliability.log. Optional: REV5_CACHE=<dir outside the
project> caches the parsed RL-3 arrays between runs (results are identical with and without it).
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import _paths  # portable paths: see pilots/_paths.py
if __name__ == "__main__": _paths.need_data()
import ast, glob as _glob, itertools, json, math, os, re, sys, time, zlib
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata
sys.path.insert(0, "pilots")
import arl_v2, hporl_v3
from rl2_files import rl2_files

T0 = time.time()
NUM_PATTERN = r"-?\d+\.?\d*(?:[eE][-+]?\d+)?|nan|-?inf"
OUT = "pilots/out/rev5_reliability"
BINS = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.97, 1.0001]          # the original bins (reliability_curve.py)
BINLAB = ["[0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,0.9)", "[0.9,0.97)", "[0.97,1]"]
_LOG = None


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True)
    if _LOG: _LOG.write(s + "\n"); _LOG.flush()


def grab(path, names):
    """Compile only the named top-level functions of an existing script (the script itself is not executed)."""
    src = open(path).read(); tree = ast.parse(src)
    ns = {"np": np, "pd": pd, "re": re, "rankdata": rankdata, "num": re.compile(NUM_PATTERN)}
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in body) == sorted(names), (path, names)
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
    return [ns[n] for n in names]


(clip,) = grab("pilots/reliability_curve.py", ["clip"])
(icc_draft,) = grab("pilots/topq_crossfit.py", ["icc"])
(rep50_load,) = grab("pilots/arl_rep50.py", ["load"]); assert NUM_PATTERN in open("pilots/arl_rep50.py").read()
(taskset_load,) = grab("pilots/taskset_full.py", ["load"])


# ----------------------------------------------------------------------------------------------- loaders
def load_rl1():
    """[(name, environment, C x S final returns)], as reliability_curve.py / topq_crossfit.py."""
    out = []
    for f in sorted(_glob.glob(_paths.DATA + "/arlbench/landscapes/*.csv")):
        n = os.path.basename(f)[:-4]; out.append((n, n.rsplit("_", 1)[0], arl_v2.load(f)[0][:, :, -1]))
    return out


def load_rl2():
    out = []
    for f in rl2_files():
        n = os.path.basename(f)[:-4]; Y = rep50_load(f)
        if np.ptp(Y.mean(1)) < 1e-9: continue                       # constant landscape, skipped by every script
        out.append((n, n.split("_", 1)[1], Y))
    return out


class _PinnedGlob:
    """glob stand-in handed to hporl_v3.load_env so that it sees only the seed-set directories recorded in
    pilots/out/hporl_v3.json (more directories have finished downloading since that file was written)."""
    def __init__(self, keep): self.keep = set(keep)
    def glob(self, pat): return [d for d in _glob.glob(pat) if os.path.basename(d) in self.keep]


def load_rl3(notes=None):
    """Landscapes of pilots/out/hporl_v3.json through hporl_v3.load_env, clipped as hporl_v3.analyse does
    (floor from all ten checkpoints), final checkpoint."""
    ref = json.load(open("pilots/out/hporl_v3.json")); cache = os.environ.get("REV5_CACHE"); out = []
    for key in sorted(ref):
        alg, env = key.split("|"); cf = os.path.join(cache, "rl3_" + key.replace("|", "_") + ".npy") if cache else None
        if cf and os.path.exists(cf):
            F = np.load(cf)
        else:
            dirs = ast.literal_eval(re.search(r"dirs=(\[.*?\])", ref[key]["note"]).group(1))
            hporl_v3.glob = _PinnedGlob(dirs)
            try: Y, note = hporl_v3.load_env(alg, env)
            finally: hporl_v3.glob = _glob
            if Y is None or note != ref[key]["note"] or Y.shape[0] != ref[key]["n_cfg"] or Y.shape[1] != ref[key]["n_seeds"]:
                msg = f"RL-3 {key}: load_env no longer reproduces hporl_v3.json ({note if Y is None else Y.shape}); skipped"
                log(msg); notes is not None and notes.append(msg); continue
            v = Y[np.isfinite(Y)]; q1, q3 = np.percentile(v, [25, 75]); fl = q1 - 3 * (q3 - q1)
            F = np.maximum(np.where(np.isfinite(Y), Y, fl), fl)[:, :, -1]
            assert abs(hporl_v3.icc(F) - ref[key]["icc_all"]) < 1e-9, key   # same array as the one behind the original analysis
            if cf: os.makedirs(cache, exist_ok=True); np.save(cf, F)
        out.append((key, env, F))
    return out


def sl_files():
    return [f for f in sorted(_glob.glob(_paths.DATA + "/taskset/*.npz")) if not f.endswith("sample.npz")]


def iter_sl(with_raw=False):
    """(name, family, C x S score) with score = clip(-final validation loss), as reliability_curve.py."""
    for f in sl_files():
        raw = -np.load(f)["ys"][:, :, -1, 1]; Y = clip(raw)
        if Y is None or np.ptp(Y.mean(1)) < 1e-9: continue
        n = os.path.basename(f)[:-4]
        yield (n, n.split("_")[0], Y, raw) if with_raw else (n, n.split("_")[0], Y)


def nP_for(coll, S):
    """Seeds used to choose the cross-fit quarter, as in the original analysis: topq_crossfit.py (RL-1 4 of 10, RL-2 20 of 50,
    SL 2 of 5) and hporl_v3.icc_topq_crossfit (RL-3: max(2, 2S // 5))."""
    return {"RL-1": 4, "RL-2": 20, "SL": 2}.get(coll) or max(2, (2 * S) // 5)


# ----------------------------------------------------------------------------------------------- statistics
Z75 = norm.ppf(0.75); _LAM = norm.pdf(Z75) / 0.25
KAPPA = 1 + Z75 * _LAM - _LAM ** 2          # variance of a standard normal truncated below at its 75th percentile


def parts(F):
    """(untruncated between-configuration variance, within-configuration variance) of the one-way ANOVA."""
    S = F.shape[1]; msw = F.var(1, ddof=1).mean()
    return (S * F.mean(1).var(ddof=1) - msw) / S, msw


def ratio(sb, msw):
    sb = max(sb, 0.0); return sb / (sb + msw + 1e-12)      # identical to the original icc()


def gauss_expected(r, S, nP):
    """Gaussian homoscedastic model with all-configurations reliability r.
    oracle: quarter chosen on the true means.  between' = kappa * between, within unchanged.
    same:   quarter chosen on the S-seed mean and measured on those seeds. The chosen means have variance
            kappa (between + within / S); the within mean square is unaffected (mean and variance of a normal sample
            are independent); so between' = kappa between - (1 - kappa) within / S, floored at zero.
    cross:  quarter chosen on an nP-seed mean with reliability rho2 = between / (between + within / nP); among the
            chosen, Var(true mean) = between (1 - rho2 (1 - kappa)); within unchanged."""
    w = 1 - r; o = KAPPA * r; sb = max(0.0, KAPPA * r - (1 - KAPPA) * w / S)
    rho2 = r / (r + w / nP + 1e-300); c = r * (1 - rho2 * (1 - KAPPA))
    return o / (o + w + 1e-12), sb / (sb + w + 1e-12), c / (c + w + 1e-12)


def seed_subsets(S, k, rng, max_enum=252, n_rand=200):
    """All k-subsets of S seeds when there are at most max_enum, else n_rand random ones."""
    if math.comb(S, k) <= max_enum:
        return [np.array(c) for c in itertools.combinations(range(S), k)], True
    return [np.sort(rng.choice(S, k, replace=False)) for _ in range(n_rand)], False


def top_by(score, q, rng):
    """Indices of the q largest scores, ties broken at random (the original analysis adds a 1e-12 jitter for the same purpose)."""
    return np.lexsort((rng.random(len(score)), -score))[:q]


def observed(Y, nP, rng):
    C, S = Y.shape; q = C // 4; m = Y.mean(1); o = {"C": C, "S": S, "nP": nP}
    sb, msw = parts(Y); o["icc_all"] = ratio(sb, msw); o["sb_all"] = max(sb, 0.0); o["msw_all"] = msw
    assert abs(o["icc_all"] - icc_draft(Y)) < 1e-12
    top = np.argsort(-m)[:q]                                  # exactly the original same-seeds pool
    sbs, msws = parts(Y[top]); o["icc_same"] = ratio(sbs, msws); o["sb_same"] = sbs; o["msw_same"] = msws
    subs, exact = seed_subsets(S, nP, rng); acc = []
    for P in subs:
        Q = np.setdiff1d(np.arange(S), P); t = top_by(Y[:, P].mean(1), q, rng); sbt, mswt = parts(Y[t][:, Q])
        sba, mswa = parts(Y[:, Q])
        acc.append((ratio(sbt, mswt), sbt, mswt, mswa, ratio(sbt, mswa), max(sba, 0.0)))
    a = np.array(acc); o["n_splits"] = len(subs); o["splits_exhaustive"] = exact
    o["icc_cross"] = float(a[:, 0].mean()); o["icc_cross_mc_se"] = 0.0 if exact else float(a[:, 0].std(ddof=1) / np.sqrt(len(a)))
    o["sb_cross"] = float(a[:, 1].mean()); o["msw_cross"] = float(a[:, 2].mean()); o["msw_allQ"] = float(a[:, 3].mean())
    o["icc_cross_pooled_noise"] = float(a[:, 4].mean())      # cross-fit between variance with the all-configurations noise
    o["sb_allQ"] = float(a[:, 5].mean())
    return o


def simulate(mu, sigma2, S, nP, R, rng, gauss_sb=None, chunk=500):
    """Both estimators on R simulated landscapes with homoscedastic normal noise. The S seeds of a configuration are
    replaced by their sufficient statistics (mean and sum of squares of the nP selection seeds and of the others),
    which is exact for normal noise. True means: mu as given, or fresh normal draws with variance gauss_sb."""
    C = len(mu); q = C // 4; nQ = S - nP; sig = math.sqrt(sigma2); same, cross = [], []
    for r0 in range(0, R, chunk):
        r = min(chunk, R - r0)
        M = mu[None, :] if gauss_sb is None else mu.mean() + math.sqrt(gauss_sb) * rng.standard_normal((r, C))
        Pm = M + sig / math.sqrt(nP) * rng.standard_normal((r, C)); Qm = M + sig / math.sqrt(nQ) * rng.standard_normal((r, C))
        SSP = sigma2 * rng.chisquare(nP - 1, (r, C)); SSQ = sigma2 * rng.chisquare(nQ - 1, (r, C))
        Xm = (nP * Pm + nQ * Qm) / S; SSW = SSP + SSQ + nP * nQ / S * (Pm - Qm) ** 2
        it = np.argpartition(-Xm, q - 1, axis=1)[:, :q]
        msw = np.take_along_axis(SSW, it, 1).mean(1) / (S - 1)
        sb = np.maximum((S * np.take_along_axis(Xm, it, 1).var(1, ddof=1) - msw) / S, 0); same.append(sb / (sb + msw + 1e-12))
        it = np.argpartition(-Pm, q - 1, axis=1)[:, :q]
        msw = np.take_along_axis(SSQ, it, 1).mean(1) / (nQ - 1)
        sb = np.maximum((nQ * np.take_along_axis(Qm, it, 1).var(1, ddof=1) - msw) / nQ, 0); cross.append(sb / (sb + msw + 1e-12))
    return np.concatenate(same), np.concatenate(cross)


def a1_landscape(coll, name, Y, R):
    rng = np.random.default_rng([505, zlib.crc32(f"{coll}|{name}".encode())])
    C, S = Y.shape; nP = nP_for(coll, S); o = observed(Y, nP, rng)
    o["gauss_oracle"], o["gauss_same"], o["gauss_cross"] = gauss_expected(o["icc_all"], S, nP)
    m = Y.mean(1); vm = m.var(ddof=1)
    mu = m.mean() + math.sqrt(o["sb_all"] / vm) * (m - m.mean())       # shrunk means with variance = sb_all
    for tag, gs in (("np", None), ("gsim", o["sb_all"])):
        s, c = simulate(mu, o["msw_all"], S, nP, R, rng, gauss_sb=gs)
        for est, v in (("same", s), ("cross", c)):
            o[f"{tag}_{est}"] = float(v.mean()); o[f"{tag}_{est}_mc_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
            o[f"{tag}_{est}_q025"], o[f"{tag}_{est}_q975"] = (float(x) for x in np.percentile(v, [2.5, 97.5]))
    o["R_sim"] = R
    return o


# ----------------------------------------------------------------------------------------------- summaries
def cboot(clusters, statfn, B=2000, seed=5):
    """statfn(index array) -> scalar or vector. Percentile bootstrap, whole clusters resampled."""
    cl = np.asarray(clusters); uniq = sorted(set(cl)); groups = [np.flatnonzero(cl == u) for u in uniq]
    rng = np.random.default_rng(seed)
    bs = np.array([statfn(np.concatenate([groups[i] for i in rng.integers(0, len(uniq), len(uniq))])) for _ in range(B)], float)
    return np.asarray(statfn(np.arange(len(cl))), float), np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)


def f3(t, fmt="%.2f"):
    return (fmt + " [" + fmt + ", " + fmt + "]") % (float(t[0]), float(t[1]), float(t[2]))


def med_mean_ci(v, clusters):
    v = np.asarray(v, float)
    return {"median": [float(x) for x in cboot(clusters, lambda i: np.nanmedian(v[i]))],
            "mean": [float(x) for x in cboot(clusters, lambda i: np.nanmean(v[i]))], "n": int(np.isfinite(v).sum()),
            "n_negative": int((v < 0).sum()), "n_positive": int((v > 0).sum())}


def a1_summary(coll, rows, clusters):
    g = lambda k: np.array([r[k] for r in rows], float); s = {"n": len(rows), "n_clusters": len(set(clusters))}
    for k in ("icc_all", "icc_same", "icc_cross", "gauss_oracle", "gauss_same", "gauss_cross", "gsim_same", "gsim_cross", "np_same", "np_cross", "icc_cross_pooled_noise"):
        s["median_" + k] = float(np.median(g(k))); s["mean_" + k] = float(np.mean(g(k)))
    for est in ("same", "cross"):
        for base in ("np", "gauss", "gauss_oracle"):
            b = g("gauss_oracle") if base == "gauss_oracle" else g(f"{base}_{est}")
            s[f"diff_{est}_minus_{base}"] = med_mean_ci(g("icc_" + est) - b, clusters)
        s[f"n_below_sim95_{est}"] = int((g("icc_" + est) < g(f"np_{est}_q025")).sum()); s[f"n_above_sim95_{est}"] = int((g("icc_" + est) > g(f"np_{est}_q975")).sum())
        # share of the drop from all configurations to the top quarter that homoscedastic range restriction produces
        a, o_, e = g("icc_all"), g("icc_" + est), g(f"np_{est}")
        s[f"share_drop_{est}_medians"] = [float(x) for x in cboot(clusters, lambda i: (np.median(a[i]) - np.median(e[i])) / (np.median(a[i]) - np.median(o_[i])))]
        s[f"share_drop_{est}_means"] = [float(x) for x in cboot(clusters, lambda i: (a[i] - e[i]).mean() / (a[i] - o_[i]).mean())]
        s[f"mc_se_np_{est}_median_over_landscapes"] = float(np.median(g(f"np_{est}_mc_se")))
    # heteroscedasticity, measured on seeds that did not choose the quarter
    wr = g("msw_cross") / g("msw_allQ"); s["within_var_ratio_cross"] = med_mean_ci(wr, clusters)
    s["within_var_ratio_cross_n_above_1"] = int((wr > 1).sum()); s["within_var_ratio_cross_quartiles"] = [float(x) for x in np.nanpercentile(wr, [25, 75])]
    s["within_sd_ratio_cross"] = med_mean_ci(np.sqrt(wr), clusters)
    s["within_var_ratio_same"] = med_mean_ci(g("msw_same") / g("msw_all"), clusters)
    s["diff_cross_pooled_noise_minus_np"] = med_mean_ci(g("icc_cross_pooled_noise") - g("np_cross"), clusters)
    return s


# ----------------------------------------------------------------------------------------------- A2
def a2_rl2(name, Y, R=500):
    rng = np.random.default_rng([506, zlib.crc32(name.encode())]); C, S = Y.shape; q = C // 4
    top50 = np.argsort(-Y.mean(1))[:q]; in_ref = np.zeros(C, bool); in_ref[top50] = True
    sbr, mswr = parts(Y[top50]); o = {"ref_same50": ratio(sbr, mswr), "ref_sb": sbr, "ref_msw": mswr, "icc_all": ratio(*parts(Y)), "C": C}
    for nP in (25, 20):
        v = []
        for _ in range(200):
            P = rng.choice(S, nP, replace=False); Q = np.setdiff1d(np.arange(S), P)
            v.append(ratio(*parts(Y[top_by(Y[:, P].mean(1), q, rng)][:, Q])))
        o[f"ref_cross{nP}"] = float(np.mean(v)); o[f"ref_cross{nP}_mc_se"] = float(np.std(v, ddof=1) / np.sqrt(len(v)))
    for n in (5, 10):
        nP = max(2, (2 * n) // 5); same, cross, ov_s, ov_c, msw_s, msw_c, sb_s, sb_c = ([] for _ in range(8))
        for _ in range(R):
            Z = Y[:, rng.choice(S, n, replace=False)]; t = top_by(Z.mean(1), q, rng); sb, msw = parts(Z[t])
            same.append(ratio(sb, msw)); ov_s.append(in_ref[t].mean()); msw_s.append(msw); sb_s.append(sb)
            subs = seed_subsets(n, nP, rng, max_enum=10, n_rand=20)[0]; c = []
            for P in subs:
                Q = np.setdiff1d(np.arange(n), P); t = top_by(Z[:, P].mean(1), q, rng); sb, msw = parts(Z[t][:, Q])
                c.append((ratio(sb, msw), in_ref[t].mean(), msw, sb))
            c = np.mean(c, 0); cross.append(c[0]); ov_c.append(c[1]); msw_c.append(c[2]); sb_c.append(c[3])
        same, cross = np.array(same), np.array(cross); mid = (same + cross) / 2; ref = o["ref_same50"]
        for tag, v in (("same", same), ("cross", cross), ("mid", mid)):
            o[f"n{n}_{tag}_mean"] = float(v.mean()); o[f"n{n}_{tag}_bias"] = float(v.mean() - ref)
            o[f"n{n}_{tag}_mc_se"] = float(v.std(ddof=1) / np.sqrt(R)); o[f"n{n}_{tag}_rmse"] = float(np.sqrt(((v - ref) ** 2).mean()))
        o[f"n{n}_bracket_draws"] = float(((same <= ref) & (ref <= cross)).mean())
        o[f"n{n}_overlap_same"] = float(np.mean(ov_s)); o[f"n{n}_overlap_cross"] = float(np.mean(ov_c))
        o[f"n{n}_msw_ratio_same"] = float(np.mean(msw_s) / mswr); o[f"n{n}_msw_ratio_cross"] = float(np.mean(msw_c) / mswr)
        o[f"n{n}_sb_ratio_same"] = float(np.mean(sb_s) / sbr) if sbr > 0 else np.nan; o[f"n{n}_sb_ratio_cross"] = float(np.mean(sb_c) / sbr) if sbr > 0 else np.nan
    o["R"] = R
    return o


def both_estimators(Y, nP, rng):
    """(same, cross) top-quarter reliability, exhaustive over the selection subsets."""
    C, S = Y.shape; q = C // 4; same = ratio(*parts(Y[np.argsort(-Y.mean(1))[:q]])); c = []
    for P in seed_subsets(S, nP, rng)[0]:
        Q = np.setdiff1d(np.arange(S), P); c.append(ratio(*parts(Y[top_by(Y[:, P].mean(1), q, rng)][:, Q])))
    return same, float(np.mean(c))


def a2_sl_variants(name, Y, raw, rng):
    """Same and cross-fit top-quarter reliability of one SL task under other treatments of the loss scale."""
    o = {}; fin = np.isfinite(raw); v = raw[fin]
    q1, q3 = np.percentile(v, [25, 75]); fl3 = q1 - 3 * (q3 - q1); fl15 = q1 - 1.5 * (q3 - q1)
    o["frac_nonfinite"] = float(1 - fin.mean()); o["frac_clipped_or_missing"] = float((Y <= fl3).mean())     # runs sitting exactly at the floor
    C, S = Y.shape; q = C // 4; m = Y.mean(1); top = np.argsort(-m)[:q]
    o["frac_cfg_any_floor"] = float((Y <= fl3).any(1).mean()); o["frac_topq_same_any_floor"] = float((Y[top] <= fl3).any(1).mean())
    o["frac_topq_means_tied"] = float(1 - len(np.unique(m[top])) / q); o["frac_runs_tied_at_best"] = float((Y >= Y.max() - 1e-12 * max(1.0, abs(Y.max()))).mean())
    variants = {"noclip": np.where(fin, raw, v.min()), "clip1.5": np.maximum(np.where(fin, raw, fl15), fl15),
                "ranks": rankdata(Y).reshape(Y.shape), "log_gap": -np.log1p((Y.max() - Y) / (np.median(np.abs(Y - np.median(Y))) + 1e-12))}
    for tag, Z in variants.items():
        if np.ptp(Z.mean(1)) < 1e-9: o[tag + "_same"] = o[tag + "_cross"] = np.nan; continue
        o[tag + "_all"] = ratio(*parts(Z)); o[tag + "_same"], o[tag + "_cross"] = both_estimators(Z, 2, rng)
    # cross-fit with 2 and with 3 selection seeds: reliability, held-out within-variance ratio, floor runs in the pool
    for nPx in (2, 3):
        acc = []
        for P in seed_subsets(S, nPx, rng)[0]:
            Q = np.setdiff1d(np.arange(S), P); t = top_by(Y[:, P].mean(1), q, rng); sb, msw = parts(Y[t][:, Q])
            acc.append((ratio(sb, msw), msw, Y[:, Q].var(1, ddof=1).mean(), (Y[t][:, Q] <= fl3).any(1).mean(), (Y[:, Q] <= fl3).any(1).mean(), np.isin(t, top).mean()))
        a = np.mean(acc, 0); o[f"cross{nPx}_icc"] = float(a[0]); o[f"cross{nPx}_within_ratio"] = float(a[1] / a[2]) if a[2] > 0 else np.nan
        o[f"cross{nPx}_pool_any_floor_heldout"] = float(a[3]); o[f"cross{nPx}_all_any_floor_heldout"] = float(a[4]); o[f"cross{nPx}_overlap_same_pool"] = float(a[5])
    # skew of seed deviations in the same-seeds quarter (mean cubed standardised deviation)
    Zt = Y[top]; dev = (Zt - Zt.mean(1, keepdims=True)) / (Zt.std(1, keepdims=True) + 1e-12); o["skew_topq"] = float(np.mean(dev ** 3))
    return o


# ----------------------------------------------------------------------------------------------- A3
def pearson_cols(A, B):
    """Column-wise Pearson correlation of two (n x r) arrays; nan where a column is constant."""
    A = A - A.mean(0); B = B - B.mean(0); den = np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-12, (A * B).sum(0) / den, np.nan)


def half_splits(S, rng, h=None, max_n=100):
    """Unordered pairs of disjoint seed sets of size h (default S // 2): all of them when at most max_n, else max_n random."""
    h = h or S // 2; out = set()
    if math.comb(S, 2 * h) * math.comb(2 * h, h) // 2 <= max_n:
        for used in itertools.combinations(range(S), 2 * h):
            for A in itertools.combinations(used, h):
                B = tuple(x for x in used if x not in A)
                if A < B: out.add((A, B))
        return [(np.array(a), np.array(b)) for a, b in sorted(out)]
    res = []
    for _ in range(max_n):
        p = rng.permutation(S); res.append((p[:h], p[h:2 * h]))
    return res


def best_of_k_weights(n, k):
    """P(the i-th largest of n scores is the largest of a uniformly random k-subset) = C(n - i, k - 1) / C(n, k), i = 1..n."""
    p = np.zeros(n); p[0] = k / n
    for j in range(1, n - k + 1): p[j] = p[j - 1] * (n - j - k + 1) / (n - j)
    return p


def exp_best(score, values, ks):
    """Exact expectation, over a uniformly random k-subset of the n columns, of values[winner], the winner being the
    column with the largest score and ties broken uniformly at random. score: (m, n); values: list of (m, n) arrays.
    Returns {k: [(m,) array per values array]}. Replaces the original Monte Carlo draw of k configurations: same
    estimand, no sampling error from the draw."""
    m, n = score.shape; order = np.argsort(-score, axis=1, kind="stable"); sc = np.take_along_axis(score, order, 1)
    new = np.ones((m, n), bool); new[:, 1:] = sc[:, 1:] != sc[:, :-1]; gid = np.cumsum(new.ravel()) - 1   # tie groups, numbered across rows
    cnt = np.bincount(gid); gm = []
    for v in values:                                       # under random tie-breaking each member of a tie group is equally likely at each of its positions
        gm.append((np.bincount(gid, weights=np.take_along_axis(v, order, 1).ravel()) / cnt)[gid].reshape(m, n))
    return {k: [(g * best_of_k_weights(n, k)).sum(1) for g in gm] for k in ks if k <= n}


def one_run_cases(S, rng, R, max_enum=1500):
    """Seed cases of reliability_curve.stats / topq_crossfit.measure: seeds permuted, A = the first S // 2, B = the rest,
    truth = mean over B, the one run = A[0]. Returns (a0, B, exhaustive): every distinct (A[0], B) once when there are
    at most max_enum (S = 3, 5, 6, 10), else R random permutations."""
    h = S // 2; nB = S - h
    if math.comb(S, nB) * h <= max_enum:
        c = [(a, B) for B in itertools.combinations(range(S), nB) for a in range(S) if a not in B]
        return np.array([a for a, _ in c]), np.array([B for _, B in c]), True
    perm = np.argsort(rng.random((R, S)), 1); return perm[:, 0], perm[:, h:], False


def one_run_pair_cases(S, rng, R, max_enum=1500):
    """As one_run_cases with the truth cut to two seeds: one run and two other seeds."""
    if S * math.comb(S - 1, 2) <= max_enum:
        c = [(a, B) for a in range(S) for B in itertools.combinations([x for x in range(S) if x != a], 2)]
        return np.array([a for a, _ in c]), np.array([B for _, B in c]), True
    perm = np.argsort(rng.random((R, S)), 1); return perm[:, 0], perm[:, 1:3], False


def pool_measures(Yq, pool, rng, R=300, k=16):
    """Reliability (variance- and rank-based) and one-run outcomes of a pool of configurations, measured on the seeds
    in Yq. Outcomes follow reliability_curve.stats / topq_crossfit.measure (see one_run_cases); the draw of k = 16
    configurations is integrated out exactly (exp_best), and the seed cases are enumerated when S <= 10."""
    Z = Yq[pool]; n, S = Z.shape; h = S // 2
    if n < 20 or np.ptp(Z.mean(1)) < 1e-9: return None
    o = {"icc": ratio(*parts(Z))}; Rk = rankdata(Z, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cm = np.corrcoef(Rk.T)
    o["rank_pair"] = float(np.nanmean(cm[np.triu_indices(S, 1)])) if np.isfinite(cm[np.triu_indices(S, 1)]).any() else np.nan
    # split-half Spearman stepped down to one run with the Spearman-Brown formula r1 = r_h / (h - (h - 1) r_h):
    # rank_sb2 from halves of 2 seeds (the same h in every collection; 1 seed when only 3 are available),
    # rank_sb from halves of S // 2 seeds (h = 2, 5 or 25 depending on the collection)
    for tag, hh in (("rank_sb2", min(2, h)), ("rank_sb", h)):
        hs = half_splits(S, rng, hh); A = np.stack([rankdata(Z[:, a].mean(1)) for a, _ in hs], 1); B = np.stack([rankdata(Z[:, b].mean(1)) for _, b in hs], 1)
        rh = pearson_cols(A, B); rh = float(np.nanmean(rh)) if np.isfinite(rh).any() else np.nan
        o[tag] = rh / (hh - (hh - 1) * rh) if np.isfinite(rh) else np.nan
    a0, Bm, exact = one_run_cases(S, rng, R); o["cases"] = int(len(a0)); o["cases_exhaustive"] = bool(exact)
    truth = Z[:, Bm].mean(2); rt = rankdata(truth, axis=0)                              # n x cases
    r = pearson_cols(Rk[:, a0], rt); o["rank"] = float(np.nanmean(r)) if np.isfinite(r).any() else np.nan
    a2, P2, _ = one_run_pair_cases(S, rng, R)
    r = pearson_cols(Rk[:, a2], rankdata(Z[:, P2].mean(2), axis=0)); o["rank2"] = float(np.nanmean(r)) if np.isfinite(r).any() else np.nan
    scale = np.percentile(truth, 95, axis=0) - np.median(truth, axis=0); sdp = math.sqrt(Z.var(1, ddof=1).mean())
    o["infl"] = o["infl_sd"] = o["infl_rank"] = np.nan
    if n >= k:
        sc = Z[:, a0].T; d, pr = exp_best(sc, [sc - truth.T, ((Rk[:, a0] - rt) / (n - 1)).T], (k,))[k]; ok = scale > 1e-9
        if ok.any(): o["infl"] = float(np.mean(d[ok] / scale[ok]))
        if sdp > 0: o["infl_sd"] = float(d.mean() / sdp)
        # scale-free: the winner's percentile rank among the pool's one-run scores minus that of its truth among the pool's truths
        o["infl_rank"] = float(pr.mean())
    return o


def nanmean_dicts(acc):
    """Key-wise mean over a list of result dictionaries, ignoring non-finite entries."""
    out = {}
    for k in acc[0]:
        v = np.array([a[k] for a in acc], float); out[k] = float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.nan
    return out


def a3_landscape(coll, name, Y):
    rng = np.random.default_rng([507, zlib.crc32(f"{coll}|{name}".encode())]); C, S = Y.shape; q = C // 4; rows = {}
    rows["all"] = pool_measures(Y, np.arange(C), rng); rows["topq_same"] = pool_measures(Y, np.argsort(-Y.mean(1))[:q], rng)
    nP = nP_for(coll, S); subs = seed_subsets(S, nP, rng, max_enum=252, n_rand=20)[0]; acc = []
    for P in subs:                                           # every selection subset for S <= 10; 20 random ones on RL-2
        Q = np.setdiff1d(np.arange(S), P); r = pool_measures(Y[:, Q], top_by(Y[:, P].mean(1), q, rng), rng, R=100)
        if r: acc.append(r)
    rows["topq_cross"] = nanmean_dicts(acc) if acc else None
    return rows


def binned(D, x, y, groups):
    """Median of outcome y (n) by bin of matching variable x, per group."""
    out = {}
    for g in groups:
        d = D[D.group == g]; xv = np.clip(d[x].values, 0, 1); b = np.digitize(xv, BINS) - 1; row = []
        for i in range(len(BINS) - 1):
            v = d[y].values[(b == i) & np.isfinite(d[y].values) & np.isfinite(d[x].values)]
            row.append((float(np.median(v)) if len(v) else np.nan, int(len(v))))
        out[g] = row
    return out


def curve_gap(tx, ty, x, y):
    """the original check: median of y in each of 20 equal bins of x among the comparison (SL) rows; then the median over
    target (RL) rows of (their y minus the SL median of their bin)."""
    grid = np.linspace(0, 1, 21); ok = np.isfinite(tx) & np.isfinite(ty); bi = np.clip(np.digitize(np.clip(tx[ok], 0, 1), grid) - 1, 0, 19)
    med = np.full(20, np.nan)
    for i in np.unique(bi): med[i] = np.median(ty[ok][bi == i])
    ok2 = np.isfinite(x) & np.isfinite(y); p = med[np.clip(np.digitize(np.clip(x[ok2], 0, 1), grid) - 1, 0, 19)]; e = y[ok2] - p
    return (float(np.nanmedian(e)) if np.isfinite(e).any() else np.nan), int(np.isfinite(e).sum()), int(ok2.sum())


def curve_gap_ci(D, target, comp, x, y, pools, B=1000, seed=5):
    t = D[(D.group == target) & D.pool.isin(pools)]; c = D[(D.group == comp) & D.pool.isin(pools)]
    est, n_used, n_all = curve_gap(c[x].values, c[y].values, t[x].values, t[y].values)
    rng = np.random.default_rng(seed); tg = [np.flatnonzero(t.cluster.values == u) for u in sorted(set(t.cluster))]; cg = [np.flatnonzero(c.cluster.values == u) for u in sorted(set(c.cluster))]
    tx, ty, cx, cy = t[x].values, t[y].values, c[x].values, c[y].values; bs = []
    for _ in range(B):
        ti = np.concatenate([tg[i] for i in rng.integers(0, len(tg), len(tg))]); ci = np.concatenate([cg[i] for i in rng.integers(0, len(cg), len(cg))])
        bs.append(curve_gap(cx[ci], cy[ci], tx[ti], ty[ti])[0])
    return [est, float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))], n_used, n_all


def md_table(header, rows):
    log("| " + " | ".join(header) + " |"); log("|" + "---|" * len(header))
    for r in rows: log("| " + " | ".join(str(x) for x in r) + " |")


def selfcheck():
    """simulate() (sufficient statistics) against raw simulated seeds pushed through the original icc(), and the
    analytic Gaussian expectations against a Gaussian simulation with a large pool."""
    rng = np.random.default_rng(1); out = []
    for C, S, nP, r in ((256, 10, 4, 0.7), (144, 5, 2, 0.8), (400, 50, 20, 0.5)):
        mu = rng.standard_normal(C) ** 3; mu = (mu - mu.mean()) / mu.std(ddof=1) * math.sqrt(r); a, b = simulate(mu, 1 - r, S, nP, 2000, np.random.default_rng(2)); same, cross = [], []
        for _ in range(600):
            Y = mu[:, None] + math.sqrt(1 - r) * rng.standard_normal((C, S)); q = C // 4
            same.append(icc_draft(Y[np.argsort(-Y.mean(1))[:q]])); cross.append(icc_draft(Y[np.argsort(-Y[:, :nP].mean(1))[:q]][:, nP:]))
        g = simulate(np.zeros(4000), 1 - r, S, nP, 200, np.random.default_rng(3), gauss_sb=r); ge = gauss_expected(r, S, nP)
        out.append({"C": C, "S": S, "nP": nP, "r": r, "same_suff": float(a.mean()), "same_brute": float(np.mean(same)), "same_brute_se": float(np.std(same, ddof=1) / math.sqrt(600)),
                    "cross_suff": float(b.mean()), "cross_brute": float(np.mean(cross)), "cross_brute_se": float(np.std(cross, ddof=1) / math.sqrt(600)),
                    "gauss_same_sim": float(g[0].mean()), "gauss_same_analytic": ge[1], "gauss_cross_sim": float(g[1].mean()), "gauss_cross_analytic": ge[2]})
        o = out[-1]; log(f"selfcheck C={C} S={S} nP={nP} r={r}: skewed means, same {o['same_suff']:.4f} vs brute force {o['same_brute']:.4f} (se {o['same_brute_se']:.4f}); cross {o['cross_suff']:.4f} vs {o['cross_brute']:.4f} (se {o['cross_brute_se']:.4f}) | "
                         f"Gaussian means, pool of 4000: same {o['gauss_same_sim']:.4f} vs analytic {o['gauss_same_analytic']:.4f}; cross {o['gauss_cross_sim']:.4f} vs analytic {o['gauss_cross_analytic']:.4f}")
    sc = np.round(rng.standard_normal((1, 40)), 1); v = rng.standard_normal((1, 40)); ex = exp_best(sc, [v], (4, 16)); br = {4: [], 16: []}
    for k in br:
        for _ in range(40000):
            idx = rng.permutation(40)[:k]; br[k].append(v[0, idx[np.argmax(sc[0, idx])]])        # first maximum of a random order = random tie-break
        log(f"selfcheck exact best-of-{k} expectation with tied scores: {ex[k][0][0]:+.4f} vs {np.mean(br[k]):+.4f} (se {np.std(br[k]) / 200:.4f}) from 40,000 random draws")
        out.append({"k": k, "exact": float(ex[k][0][0]), "brute": float(np.mean(br[k])), "brute_se": float(np.std(br[k]) / 200)})
    return out


# ----------------------------------------------------------------------------------------------- main
def main():
    global _LOG
    _LOG = open(OUT + ".log", "w"); res = {"notes": [], "definitions": {"kappa": KAPPA}}
    limit = int(os.environ.get("REV5_SL_LIMIT", "0"))             # debugging only; 0 = all tasks
    log(f"rev5_reliability.py  numpy {np.__version__}  kappa (variance kept by the top quarter of a normal) = {KAPPA:.4f}")
    res["selfcheck"] = selfcheck()
    colls = {"RL-1": load_rl1(), "RL-2": load_rl2()}; log(f"loaded RL-1 ({len(colls['RL-1'])}) and RL-2 ({len(colls['RL-2'])}) at {time.time() - T0:.0f}s")
    colls["RL-3"] = load_rl3(res["notes"]); log(f"loaded RL-3 ({len(colls['RL-3'])} of 27 landscapes in hporl_v3.json) at {time.time() - T0:.0f}s")
    R_SIM = {"RL-1": 2000, "RL-2": 2000, "RL-3": 2000, "SL": 300}
    A1 = {c: {} for c in ("RL-1", "RL-2", "RL-3", "SL")}; CL = {c: {} for c in A1}; A3rows = []; SLv = {}

    def a3_add(coll, name, cl, Y):
        for pool, r in a3_landscape(coll, name, Y).items():
            if r: A3rows.append({"coll": coll, "group": {"RL-1": "RL", "RL-2": "RL"}.get(coll, coll), "name": name, "cluster": f"{coll[:2]}:{cl}", "pool": pool, **r})

    for coll in ("RL-1", "RL-2", "RL-3"):
        for name, cl, Y in colls[coll]:
            if Y.shape[0] < 64 or np.ptp(Y.mean(1)) < 1e-9: continue
            A1[coll][name] = a1_landscape(coll, name, Y, R_SIM[coll]); CL[coll][name] = cl; a3_add(coll, name, cl, Y)
        log(f"A1/A3 {coll} done at {time.time() - T0:.0f}s")
    A2 = {name: a2_rl2(name, Y) for name, cl, Y in colls["RL-2"]}; log(f"A2 RL-2 subsampling done at {time.time() - T0:.0f}s")
    n_sl = 0
    for name, fam, Y, raw in iter_sl(with_raw=True):
        if Y.shape[0] < 64: continue
        A1["SL"][name] = a1_landscape("SL", name, Y, R_SIM["SL"]); CL["SL"][name] = fam; a3_add("SL", name, fam, Y)
        SLv[name] = a2_sl_variants(name, Y, raw, np.random.default_rng([508, zlib.crc32(name.encode())]))
        n_sl += 1
        if n_sl % 200 == 0: log(f"   SL {n_sl} tasks at {time.time() - T0:.0f}s")
        if limit and n_sl >= limit: break
    log(f"A1/A2/A3 SL done ({n_sl} tasks; all tasks used, no subsampling{' EXCEPT debugging limit' if limit else ''}) at {time.time() - T0:.0f}s")

    # ------------------------------------------------------------------ A1 report
    S1 = {}
    for coll in A1:
        names = list(A1[coll]); S1[coll] = a1_summary(coll, [A1[coll][n] for n in names], [CL[coll][n] for n in names])
    res["A1"] = {"per_landscape": A1, "summary": S1, "R_sim": R_SIM}
    log("\n## A1. Top-quarter reliability: observed against homoscedastic range restriction (medians over landscapes or tasks)\n")
    md_table(["Collection", "n (clusters)", "All configs", "Gaussian oracle (i)", "Observed, same seeds", "Expected same: Gaussian analytic / Gaussian sim / own means (ii)", "Observed, cross-fit", "Expected cross: Gaussian analytic / Gaussian sim / own means (ii)"],
             [[c, f"{s['n']} ({s['n_clusters']})", f"{s['median_icc_all']:.2f}", f"{s['median_gauss_oracle']:.2f}", f"{s['median_icc_same']:.2f}",
               f"{s['median_gauss_same']:.2f} / {s['median_gsim_same']:.2f} / {s['median_np_same']:.2f}", f"{s['median_icc_cross']:.2f}",
               f"{s['median_gauss_cross']:.2f} / {s['median_gsim_cross']:.2f} / {s['median_np_cross']:.2f}"] for c, s in S1.items()])
    log("\nSame table, means over landscapes or tasks\n")
    md_table(["Collection", "All configs", "Gaussian oracle (i)", "Observed same", "Expected same (ii)", "Observed cross", "Expected cross (ii)"],
             [[c, f"{s['mean_icc_all']:.2f}", f"{s['mean_gauss_oracle']:.2f}", f"{s['mean_icc_same']:.2f}", f"{s['mean_np_same']:.2f}", f"{s['mean_icc_cross']:.2f}", f"{s['mean_np_cross']:.2f}"] for c, s in S1.items()])
    log("\nPer-landscape difference, observed minus expected under (ii), with cluster-bootstrap 95% intervals; count below / above the simulation's central 95% range\n")
    md_table(["Collection", "same: median", "same: mean", "same: n<0 / n", "same: below / above sim 95%", "cross: median", "cross: mean", "cross: n<0 / n", "cross: below / above sim 95%"],
             [[c, f3(s["diff_same_minus_np"]["median"], "%+.3f"), f3(s["diff_same_minus_np"]["mean"], "%+.3f"), f"{s['diff_same_minus_np']['n_negative']} / {s['n']}", f"{s['n_below_sim95_same']} / {s['n_above_sim95_same']}",
               f3(s["diff_cross_minus_np"]["median"], "%+.3f"), f3(s["diff_cross_minus_np"]["mean"], "%+.3f"), f"{s['diff_cross_minus_np']['n_negative']} / {s['n']}", f"{s['n_below_sim95_cross']} / {s['n_above_sim95_cross']}"] for c, s in S1.items()])
    log("\nPer-landscape difference, observed minus the Gaussian oracle (i) (alternative formula)\n")
    md_table(["Collection", "same: median", "same: mean", "cross: median", "cross: mean"],
             [[c, f3(s["diff_same_minus_gauss_oracle"]["median"], "%+.3f"), f3(s["diff_same_minus_gauss_oracle"]["mean"], "%+.3f"), f3(s["diff_cross_minus_gauss_oracle"]["median"], "%+.3f"), f3(s["diff_cross_minus_gauss_oracle"]["mean"], "%+.3f")] for c, s in S1.items()])
    log("\nShare of the drop (all configurations -> top quarter) that homoscedastic range restriction (ii) produces\n")
    md_table(["Collection", "same: ratio of median drops", "same: ratio of mean drops", "cross: ratio of median drops", "cross: ratio of mean drops"],
             [[c, f3(s["share_drop_same_medians"]), f3(s["share_drop_same_means"]), f3(s["share_drop_cross_medians"]), f3(s["share_drop_cross_means"])] for c, s in S1.items()])
    log("\nHeteroscedasticity: within-configuration variance of the cross-fit top quarter over that of all configurations (both on the seeds not used to choose); 1 = homoscedastic\n")
    md_table(["Collection", "variance ratio: median", "variance ratio: mean", "quartiles", "n > 1 / n", "SD ratio: median", "same-seeds pool variance ratio: median", "cross-fit reliability with pooled noise minus expected (ii): median", "mean"],
             [[c, f3(s["within_var_ratio_cross"]["median"]), f3(s["within_var_ratio_cross"]["mean"]), "%.2f, %.2f" % tuple(s["within_var_ratio_cross_quartiles"]), f"{s['within_var_ratio_cross_n_above_1']} / {s['n']}",
               f3(s["within_sd_ratio_cross"]["median"]), f3(s["within_var_ratio_same"]["median"]), f3(s["diff_cross_pooled_noise_minus_np"]["median"], "%+.3f"), f3(s["diff_cross_pooled_noise_minus_np"]["mean"], "%+.3f")] for c, s in S1.items()])
    log("\nMonte Carlo: simulated expectations use R = %s landscapes each; median Monte Carlo standard error of one landscape's expectation: " % R_SIM
        + "; ".join(f"{c} same {s['mc_se_np_same_median_over_landscapes']:.4f} cross {s['mc_se_np_cross_median_over_landscapes']:.4f}" for c, s in S1.items()))
    log("Observed cross-fit: every selection subset enumerated (RL-1 210, RL-3 10 or 210, SL 10); RL-2 200 random subsets, median Monte Carlo SE %.4f" % np.median([r["icc_cross_mc_se"] for r in A1["RL-2"].values()]))

    # baselines against the original files
    base = {}
    rc = pd.read_csv("pilots/out/reliability_curve.csv"); tc = pd.read_csv("pilots/out/topq_crossfit.csv"); h3 = json.load(open("pilots/out/hporl_v3.json"))
    rl1n = set(A1["RL-1"])
    for coll in ("RL-1", "RL-2", "SL"):
        names = list(A1[coll]); t = tc[tc.coll == coll].set_index("name")
        r = rc[rc["domain"] == ("SL" if coll == "SL" else "RL")]
        if coll == "RL-1": r = r[r["name"].isin(rl1n)]
        if coll == "RL-2": r = r[r["name"].str.startswith("r50_")]
        base[coll] = {"draft_all": float(r[r.pool == "all"].icc.median()), "draft_same": float(t.icc_same.median()), "draft_cross": float(t.icc_cross.median()),
                      "rev5_all": S1[coll]["median_icc_all"], "rev5_same": S1[coll]["median_icc_same"], "rev5_cross": S1[coll]["median_icc_cross"],
                      "max_abs_diff_same_per_landscape": float(np.max([abs(A1[coll][n]["icc_same"] - t.icc_same[n]) for n in names if n in t.index])),
                      "max_abs_diff_cross_per_landscape": float(np.max([abs(A1[coll][n]["icc_cross"] - t.icc_cross[n]) for n in names if n in t.index])),
                      "n_draft": int(len(t)), "n_rev5": len(names)}
    names = list(A1["RL-3"])
    base["RL-3"] = {"draft_all": float(np.median([h3[n]["icc_all"] for n in names])), "draft_same": float(np.median([h3[n]["icc_topq"] for n in names])), "draft_cross": float(np.median([h3[n]["icc_topq_crossfit"] for n in names])),
                    "rev5_all": S1["RL-3"]["median_icc_all"], "rev5_same": S1["RL-3"]["median_icc_same"], "rev5_cross": S1["RL-3"]["median_icc_cross"],
                    "max_abs_diff_same_per_landscape": float(np.max([abs(A1["RL-3"][n]["icc_same"] - h3[n]["icc_topq"]) for n in names])),
                    "max_abs_diff_cross_per_landscape": float(np.max([abs(A1["RL-3"][n]["icc_cross"] - h3[n]["icc_topq_crossfit"]) for n in names])), "n_draft": len(h3), "n_rev5": len(names),
                    "draft_text_13_env": {"all": 0.84, "topq": "0.27 to 0.37"}}
    # the original RL-2 cross-fit estimate uses 20 random 20/30 splits; its Monte Carlo spread, from 30 independent replicates
    reps_ = []
    for sd_ in range(30):
        rg = np.random.default_rng([509, sd_]); vals = []
        for name, cl, Y in colls["RL-2"]:
            C, S = Y.shape; cf = []
            for _ in range(20):
                perm = rg.permutation(S); P, Q = perm[:20], perm[20:]
                cf.append(icc_draft(Y[np.argsort(-Y[:, P].mean(1) + 1e-12 * rg.standard_normal(C))[: C // 4]][:, Q]))
            vals.append(np.mean(cf))
        reps_.append(np.median(vals))
    base["RL-2"]["draft_cross_20split_replicates"] = {"mean": float(np.mean(reps_)), "sd": float(np.std(reps_, ddof=1)), "min": float(np.min(reps_)), "max": float(np.max(reps_)), "n": 30}
    res["A1"]["baseline_check"] = base
    log("\nBaseline check: medians recomputed here against the files behind the original analysis (reliability_curve.csv, topq_crossfit.csv, hporl_v3.json)\n")
    md_table(["Collection", "n draft file / here", "all: draft / here", "same: draft / here", "cross: draft / here", "largest per-landscape |difference| same", "cross"],
             [[c, f"{b['n_draft']} / {b['n_rev5']}", f"{b['draft_all']:.3f} / {b['rev5_all']:.3f}", f"{b['draft_same']:.3f} / {b['rev5_same']:.3f}", f"{b['draft_cross']:.3f} / {b['rev5_cross']:.3f}", f"{b['max_abs_diff_same_per_landscape']:.4f}", f"{b['max_abs_diff_cross_per_landscape']:.4f}"] for c, b in base.items()])
    b = base["RL-2"]["draft_cross_20split_replicates"]
    log(f"\nRL-2 cross-fit median: the original estimator (20 random 20/30 splits) rerun with 30 other random seeds gives mean {b['mean']:.3f}, SD {b['sd']:.3f}, range {b['min']:.3f} to {b['max']:.3f}; the original file has {base['RL-2']['draft_cross']:.3f}; here (200 splits) {base['RL-2']['rev5_cross']:.3f}.")

    # ------------------------------------------------------------------ A2 report
    names = list(A2); env = [CL["RL-2"][n] for n in names]; g = lambda k: np.array([A2[n][k] for n in names], float); S2 = {"n": len(names), "n_env": len(set(env))}
    for k in ("ref_same50", "ref_cross25", "ref_cross20"): S2["median_" + k] = float(np.median(g(k))); S2["mean_" + k] = float(np.mean(g(k)))
    S2["ref_cross25_minus_same50"] = med_mean_ci(g("ref_cross25") - g("ref_same50"), env); S2["ref_cross20_minus_same50"] = med_mean_ci(g("ref_cross20") - g("ref_same50"), env)
    for n in (5, 10):
        for tag in ("same", "cross", "mid"):
            S2[f"n{n}_{tag}_bias"] = med_mean_ci(g(f"n{n}_{tag}_bias"), env); S2[f"n{n}_{tag}_median_value"] = float(np.median(g(f"n{n}_{tag}_mean")))
            S2[f"n{n}_{tag}_bias_vs_cross25"] = med_mean_ci(g(f"n{n}_{tag}_mean") - g("ref_cross25"), env)
            S2[f"n{n}_{tag}_rmse_median"] = float(np.median(g(f"n{n}_{tag}_rmse"))); S2[f"n{n}_{tag}_abs_bias_median"] = float(np.median(np.abs(g(f"n{n}_{tag}_bias"))))
            S2[f"n{n}_{tag}_mc_se_median"] = float(np.median(g(f"n{n}_{tag}_mc_se")))
        S2[f"n{n}_bracket_landscapes"] = int(((g(f"n{n}_same_mean") <= g("ref_same50")) & (g("ref_same50") <= g(f"n{n}_cross_mean"))).sum())
        S2[f"n{n}_bracket_landscapes_vs_cross25"] = int(((g(f"n{n}_same_mean") <= g("ref_cross25")) & (g("ref_cross25") <= g(f"n{n}_cross_mean"))).sum())
        S2[f"n{n}_cross_above_same_landscapes"] = int((g(f"n{n}_cross_mean") > g(f"n{n}_same_mean")).sum())
        S2[f"n{n}_bracket_draws_median"] = float(np.median(g(f"n{n}_bracket_draws")))
        for k in ("overlap_same", "overlap_cross", "msw_ratio_same", "msw_ratio_cross", "sb_ratio_same", "sb_ratio_cross"): S2[f"n{n}_{k}_median"] = float(np.nanmedian(g(f"n{n}_{k}")))
    res["A2"] = {"rl2_per_landscape": A2, "rl2_summary": S2}
    log("\n## A2. Direction of the two top-quarter estimators, RL-2 (19 landscapes, 10 environments; 500 random seed subsets per landscape and size)\n")
    log(f"Reference (top quarter by all 50 seeds, reliability on those seeds): median {S2['median_ref_same50']:.3f}, mean {S2['mean_ref_same50']:.3f}. "
        f"25/25 cross-fit on all 50 seeds: median {S2['median_ref_cross25']:.3f}, mean {S2['mean_ref_cross25']:.3f}; per-landscape difference from the reference median {f3(S2['ref_cross25_minus_same50']['median'], '%+.3f')}, mean {f3(S2['ref_cross25_minus_same50']['mean'], '%+.3f')}. "
        f"Original 20/30 cross-fit: median {S2['median_ref_cross20']:.3f}; difference median {f3(S2['ref_cross20_minus_same50']['median'], '%+.3f')}.\n")
    md_table(["Seeds", "Estimator", "Median value", "Bias vs 50-seed reference: median", "mean", "n<0 / n>0 of 19", "Bias vs 25/25 cross-fit: median", "Median |bias|", "Median RMSE of one draw", "Median MC SE"],
             [[n, {"same": "same seeds", "cross": f"cross-fit ({max(2, 2 * n // 5)} choose, {n - max(2, 2 * n // 5)} measure)", "mid": "midpoint of the two"}[tag], f"{S2[f'n{n}_{tag}_median_value']:.3f}",
               f3(S2[f"n{n}_{tag}_bias"]["median"], "%+.3f"), f3(S2[f"n{n}_{tag}_bias"]["mean"], "%+.3f"), f"{S2[f'n{n}_{tag}_bias']['n_negative']} / {S2[f'n{n}_{tag}_bias']['n_positive']}",
               f3(S2[f"n{n}_{tag}_bias_vs_cross25"]["median"], "%+.3f"), f"{S2[f'n{n}_{tag}_abs_bias_median']:.3f}", f"{S2[f'n{n}_{tag}_rmse_median']:.3f}", f"{S2[f'n{n}_{tag}_mc_se_median']:.4f}"] for n in (5, 10) for tag in ("same", "cross", "mid")])
    for n in (5, 10):
        log(f"\n{n} seeds: landscapes where same <= reference <= cross (means over subsets): {S2[f'n{n}_bracket_landscapes']} of 19 (against the 25/25 reference: {S2[f'n{n}_bracket_landscapes_vs_cross25']}); cross above same in {S2[f'n{n}_cross_above_same_landscapes']} of 19; "
            f"single draws that bracket the reference: median share {S2[f'n{n}_bracket_draws_median']:.2f}. Share of the chosen pool inside the reference top quarter: same {S2[f'n{n}_overlap_same_median']:.2f}, cross {S2[f'n{n}_overlap_cross_median']:.2f}. "
            f"Pool's within-configuration variance over the reference pool's: same {S2[f'n{n}_msw_ratio_same_median']:.2f}, cross {S2[f'n{n}_msw_ratio_cross_median']:.2f}; untruncated between-configuration variance over the reference's: same {S2[f'n{n}_sb_ratio_same_median']:.2f}, cross {S2[f'n{n}_sb_ratio_cross_median']:.2f}.")
    log("\nRL-2 per landscape: reference | 5 seeds same, cross | 10 seeds same, cross")
    for n_ in names: log(f"   {n_:34s} {A2[n_]['ref_same50']:.3f} (25/25 {A2[n_]['ref_cross25']:.3f}) | {A2[n_]['n5_same_mean']:.3f} {A2[n_]['n5_cross_mean']:.3f} | {A2[n_]['n10_same_mean']:.3f} {A2[n_]['n10_cross_mean']:.3f}")

    # SL reversal
    names = list(A1["SL"]); fam = [CL["SL"][n] for n in names]; g1 = lambda k: np.array([A1["SL"][n][k] for n in names], float); gv = lambda k: np.array([SLv[n].get(k, np.nan) for n in names], float)
    rev = g1("icc_same") > g1("icc_cross"); SLs = {"n": len(names), "share_same_above_cross": float(rev.mean()), "median_same": float(np.median(g1("icc_same"))), "median_cross": float(np.median(g1("icc_cross")))}
    SLs["expected_share_same_above_cross_homoscedastic"] = float((g1("np_same") > g1("np_cross")).mean())
    wr_s = g1("msw_same") / g1("msw_all"); wr_c = g1("msw_cross") / g1("msw_allQ"); SLs["within_var_ratio_same"] = med_mean_ci(wr_s, fam); SLs["within_var_ratio_cross"] = med_mean_ci(wr_c, fam)
    SLs["within_var_cross_over_same"] = med_mean_ci(g1("msw_cross") / (g1("msw_same") + 1e-300), fam); SLs["between_var_cross_over_same"] = med_mean_ci(g1("sb_cross") / (np.maximum(g1("sb_same"), 0) + 1e-300), fam)
    # same-seeds between variance with the cross-fit pool's within variance: removes the variance suppression
    swap = np.array([ratio(A1["SL"][n]["sb_same"], A1["SL"][n]["msw_cross"]) for n in names]); SLs["median_same_with_cross_noise"] = float(np.median(swap)); SLs["share_same_with_cross_noise_above_cross"] = float((swap > g1("icc_cross")).mean())
    SLs["cross3"] = {"median_icc": float(np.median(gv("cross3_icc"))), "share_same_above": float((g1("icc_same") > gv("cross3_icc")).mean()), "median_within_ratio": float(np.nanmedian(gv("cross3_within_ratio"))),
                     "median_overlap_same_pool": float(np.median(gv("cross3_overlap_same_pool"))), "median_overlap_same_pool_2": float(np.median(gv("cross2_overlap_same_pool")))}
    for grp, mask in (("all_tasks", np.ones(len(names), bool)), ("reversed", rev), ("not_reversed", ~rev)):
        SLs[grp] = {"n": int(mask.sum()), "median_within_var_ratio_same": float(np.nanmedian(wr_s[mask])), "median_within_var_ratio_cross": float(np.nanmedian(wr_c[mask])), "median_skew_topq": float(np.nanmedian(gv("skew_topq")[mask])),
                    "median_frac_clipped_or_missing": float(np.median(gv("frac_clipped_or_missing")[mask])), "median_frac_cfg_any_floor": float(np.median(gv("frac_cfg_any_floor")[mask])), "median_frac_topq_same_any_floor": float(np.median(gv("frac_topq_same_any_floor")[mask])),
                    "median_cross2_pool_any_floor_heldout": float(np.median(gv("cross2_pool_any_floor_heldout")[mask])), "mean_cross2_pool_any_floor_heldout": float(np.mean(gv("cross2_pool_any_floor_heldout")[mask])),
                    "mean_frac_topq_same_any_floor": float(np.mean(gv("frac_topq_same_any_floor")[mask])), "mean_frac_cfg_any_floor": float(np.mean(gv("frac_cfg_any_floor")[mask])),
                    "median_cross2_overlap_same_pool": float(np.median(gv("cross2_overlap_same_pool")[mask])), "median_cross3_icc": float(np.median(gv("cross3_icc")[mask])), "median_cross3_within_ratio": float(np.nanmedian(gv("cross3_within_ratio")[mask])),
                    "median_icc_same": float(np.median(g1("icc_same")[mask])), "median_icc_cross": float(np.median(g1("icc_cross")[mask])),
                    "median_frac_topq_means_tied": float(np.median(gv("frac_topq_means_tied")[mask])), "share_any_topq_ties": float((gv("frac_topq_means_tied")[mask] > 0).mean()), "median_icc_all": float(np.median(g1("icc_all")[mask]))}
    from scipy.stats import spearmanr
    SLs["spearman_gap_vs_log_within_ratio"] = float(spearmanr(g1("icc_same") - g1("icc_cross"), np.log((g1("msw_cross") + 1e-300) / (g1("msw_same") + 1e-300)))[0])
    SLs["spearman_gap_vs_skew"] = float(spearmanr(g1("icc_same") - g1("icc_cross"), gv("skew_topq"), nan_policy="omit")[0])
    SLs["variants"] = {"draft (floor Q1 - 3 IQR)": {"median_all": float(np.median(g1("icc_all"))), "median_same": SLs["median_same"], "median_cross": SLs["median_cross"], "share_same_above_cross": SLs["share_same_above_cross"], "n": len(names)}}
    for tag, lab in (("noclip", "no clipping (non-finite -> worst finite value)"), ("clip1.5", "floor Q1 - 1.5 IQR"), ("ranks", "pooled ranks of all runs"), ("log_gap", "log of the gap to the best run (in MADs)")):
        s_, c_ = gv(tag + "_same"), gv(tag + "_cross"); ok = np.isfinite(s_) & np.isfinite(c_)
        SLs["variants"][lab] = {"median_all": float(np.nanmedian(gv(tag + "_all"))), "median_same": float(np.median(s_[ok])), "median_cross": float(np.median(c_[ok])), "share_same_above_cross": float((s_[ok] > c_[ok]).mean()), "n": int(ok.sum())}
    res["A2"]["sl_per_task"] = SLv; res["A2"]["sl_summary"] = SLs
    log(f"\n## A2b. Why 'same' exceeds 'cross' on SL ({len(names)} tasks, 5 seeds: 2 choose, 3 measure; all 10 choices enumerated)\n")
    log(f"same > cross in {SLs['share_same_above_cross']:.1%} of tasks (medians {SLs['median_same']:.3f} against {SLs['median_cross']:.3f}); under homoscedastic normal noise (ii) the simulated expectations have same > cross in {SLs['expected_share_same_above_cross_homoscedastic']:.1%} of tasks.")
    log(f"Within-configuration variance of the chosen quarter over that of all configurations: same-seeds pool median {f3(SLs['within_var_ratio_same']['median'], '%.3f')}, cross-fit pool (held-out seeds) median {f3(SLs['within_var_ratio_cross']['median'], '%.3f')}.")
    log(f"Cross-fit pool's within variance over the same-seeds pool's: median {f3(SLs['within_var_cross_over_same']['median'])}; between variance, cross over same: median {f3(SLs['between_var_cross_over_same']['median'])}.")
    log(f"Same-seeds between variance combined with the cross-fit pool's within variance: median reliability {SLs['median_same_with_cross_noise']:.3f}; still above cross in {SLs['share_same_with_cross_noise_above_cross']:.1%} of tasks.")
    log(f"Rank correlation over tasks of (same - cross) with log(within variance cross / same): {SLs['spearman_gap_vs_log_within_ratio']:+.2f}; with the skew of seed deviations in the top quarter: {SLs['spearman_gap_vs_skew']:+.2f}.\n")
    log(f"Cross-fit with 3 seeds to choose and 2 to measure: median {SLs['cross3']['median_icc']:.3f}; same > that in {SLs['cross3']['share_same_above']:.1%} of tasks; held-out within-variance ratio median {SLs['cross3']['median_within_ratio']:.2f}. Share of the cross-fit pool that is also in the same-seeds pool: 2 seeds {SLs['cross3']['median_overlap_same_pool_2']:.2f}, 3 seeds {SLs['cross3']['median_overlap_same_pool']:.2f}.\n")
    md_table(["Tasks", "n", "median same / cross (2+3) / cross (3+2)", "median reliability, all", "within-variance ratio, same pool", "within-variance ratio, cross pool (held-out seeds)", "skew of top-quarter seed deviations", "share of runs at the floor", "configs with any of 5 runs at the floor: median; mean", "same-pool configs with any run at the floor: median; mean", "cross-fit pool configs with a held-out run at the floor: median; mean", "top-quarter means tied (median share; tasks with any)"],
             [[k, v["n"], f"{v['median_icc_same']:.3f} / {v['median_icc_cross']:.3f} / {v['median_cross3_icc']:.3f}", f"{v['median_icc_all']:.3f}", f"{v['median_within_var_ratio_same']:.3f}", f"{v['median_within_var_ratio_cross']:.3f}", f"{v['median_skew_topq']:+.2f}", f"{v['median_frac_clipped_or_missing']:.3f}",
               f"{v['median_frac_cfg_any_floor']:.3f}; {v['mean_frac_cfg_any_floor']:.3f}", f"{v['median_frac_topq_same_any_floor']:.4f}; {v['mean_frac_topq_same_any_floor']:.4f}", f"{v['median_cross2_pool_any_floor_heldout']:.4f}; {v['mean_cross2_pool_any_floor_heldout']:.4f}", f"{v['median_frac_topq_means_tied']:.3f}; {v['share_any_topq_ties']:.1%}"]
              for k, v in (("all", SLs["all_tasks"]), ("same > cross", SLs["reversed"]), ("same <= cross", SLs["not_reversed"]))])
    log("")
    md_table(["Treatment of the loss", "n", "median all", "median same", "median cross", "share of tasks with same > cross"], [[k, v["n"], f"{v['median_all']:.3f}", f"{v['median_same']:.3f}", f"{v['median_cross']:.3f}", f"{v['share_same_above_cross']:.1%}"] for k, v in SLs["variants"].items()])
    log("\nSame comparison of pool variances in the RL collections (median within-variance ratio, same-seeds pool / cross-fit pool; share of landscapes with same > cross): "
        + "; ".join(f"{c} {S1[c]['within_var_ratio_same']['median'][0]:.2f} / {S1[c]['within_var_ratio_cross']['median'][0]:.2f}; {np.mean([r['icc_same'] > r['icc_cross'] for r in A1[c].values()]):.0%}" for c in ("RL-1", "RL-2", "RL-3")))

    # ------------------------------------------------------------------ A3 report
    D = pd.DataFrame(A3rows); res["A3"] = {"rows": A3rows}; groups = ["RL", "RL-3", "SL"]
    log("\n## A3. RL against SL at matched reliability; RL = RL-1 + RL-2 as in the original analysis, RL-3 shown separately\n")
    log("One-run outcomes: the draw of 16 configurations is integrated out exactly and the seed cases are enumerated for S <= 10 (RL-1, RL-3, SL: no Monte Carlo error); RL-2 uses 300 random seed permutations (100 per cross-fit split, 20 splits).")
    log("Rank-based reliability of one run: (p) mean Spearman between two single runs; (s2) split-half Spearman of 2-seed means stepped down to one run with Spearman-Brown (same halves in every collection); (sS) the same from halves of S // 2 seeds (2 for SL and most of RL-3, 5 for RL-1, 25 for RL-2: not the same step in every collection).\n")
    relt = {}
    for coll in ("RL-1", "RL-2", "RL-3", "SL"):
        for pool in ("all", "topq_same", "topq_cross"):
            d = D[(D.coll == coll) & (D.pool == pool)]; relt[f"{coll}|{pool}"] = {k: float(d[k].median()) for k in ("icc", "rank_pair", "rank_sb2", "rank_sb", "rank", "rank2", "infl", "infl_sd", "infl_rank")} | {"n": int(len(d))}
    res["A3"]["reliability_by_pool"] = relt
    md_table(["Collection", "Pool", "n", "ICC", "rank-based (p)", "rank-based (s2)", "rank-based (sS)", "one-run rank vs truth", "same, truth = 2 seeds", "best-of-16 inflation, pool gap units", "pool seed-SD units", "percentile-rank units"],
             [[k.split("|")[0], k.split("|")[1], v["n"]] + [f"{v[x]:.2f}" for x in ("icc", "rank_pair", "rank_sb2", "rank_sb", "rank", "rank2", "infl", "infl_sd", "infl_rank")] for k, v in relt.items()])
    res["A3"]["binned"] = {}; res["A3"]["curve_gap"] = {}
    OUTC = (("rank", "one-run rank vs truth (draft split)"), ("rank2", "one-run rank vs 2-seed truth"), ("infl", "inflation, pool-gap units"), ("infl_sd", "inflation, seed-SD units"), ("infl_rank", "inflation, percentile-rank units"))
    for pools, plab in ((("all", "topq_same"), "all + top quarter (same seeds), the original rows"), (("all", "topq_cross"), "all + top quarter (cross-fit)"), (("all",), "all configurations only")):
        Dp = D[D.pool.isin(pools)]
        for x, xlab in (("icc", "ICC (the original matching variable)"), ("rank_pair", "rank-based reliability (p), two single runs"), ("rank_sb2", "rank-based reliability (s2), Spearman-Brown from 2-seed halves"), ("rank_sb", "rank-based reliability (sS), Spearman-Brown from S // 2-seed halves")):
            for y, ylab in OUTC:
                key = f"{'+'.join(pools)}|{x}|{y}"; res["A3"]["binned"][key] = binned(Dp, x, y, groups)
                res["A3"]["curve_gap"][key] = {t: curve_gap_ci(D, t, "SL", x, y, pools) for t in ("RL", "RL-3")}
            if x == "rank_sb" or (pools != ("all", "topq_same") and x != "rank_pair"): continue
            log(f"\nMatched on {xlab}; pools: {plab}. Median (n) per bin.\n")
            hdr = ["Bin"] + [f"{g_}: {ylab}" for y, ylab in OUTC for g_ in groups]
            rows_ = []
            for i, bl in enumerate(BINLAB):
                rows_.append([bl] + [("%.2f (%d)" % res["A3"]["binned"][f"{'+'.join(pools)}|{x}|{y}"][g_][i]) if res["A3"]["binned"][f"{'+'.join(pools)}|{x}|{y}"][g_][i][1] else "-" for y, _ in OUTC for g_ in groups])
            md_table(hdr, rows_)
    log("\nMedian over RL rows of (RL outcome minus the SL median at the same reliability, 20 bins), with cluster-bootstrap 95% intervals (RL environments and SL families resampled); rows used of rows available\n")
    rows_ = []
    for key, v in res["A3"]["curve_gap"].items():
        pools, x, y = key.split("|"); rows_.append([pools, x, y] + [f"{f3(v[t][0], '%+.2f')} ({v[t][1]} of {v[t][2]})" for t in ("RL", "RL-3")])
    md_table(["Pools", "Matched on", "Outcome", "RL-1 + RL-2 minus SL", "RL-3 minus SL"], rows_)
    # does the ICC understate SL's rank reliability?
    d = D[D.pool.isin(("all", "topq_same"))]; und = {}
    for i, bl in enumerate(BINLAB):
        for g_ in groups:
            dd = d[(d.group == g_) & (np.digitize(d.icc.clip(0, 1), BINS) - 1 == i)]; und[f"{bl}|{g_}"] = (float(dd.rank_pair.median()) if len(dd) else np.nan, float(dd.rank_sb2.median()) if len(dd) else np.nan, int(len(dd)))
    res["A3"]["rank_reliability_within_icc_bins"] = und
    log("\nRank-based reliability inside the original ICC bins (pools all + top quarter same seeds): median (p) / (s2) (n)\n")
    md_table(["ICC bin"] + groups, [[bl] + [("%.2f / %.2f (%d)" % und[f"{bl}|{g_}"]) if und[f"{bl}|{g_}"][2] else "-" for g_ in groups] for bl in BINLAB])
    res["runtime_s"] = time.time() - T0; res["sl_tasks_used"] = n_sl
    json.dump(res, open(OUT + ".json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    log(f"\ndone in {time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
