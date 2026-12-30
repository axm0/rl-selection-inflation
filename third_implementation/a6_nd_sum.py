import json, math, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import a6_core as co
ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))); S = ROOT + "/third_implementation"; pc = lambda x: "%.1f" % (100 * x)
def fit(ms, ys):
    X = np.column_stack([np.ones(len(ms)), 1 / np.sqrt(np.array(ms, float))]); a, b = np.linalg.lstsq(X, np.array(ys, float), rcond=None)[0]; return float(a), float(b)
def medmc(v, s, stat=np.median):
    rng = np.random.default_rng(4); sim = stat(v[None, :] + s[None, :] * rng.standard_normal((2000, len(v))), 1); return float(sim.std())

print("################ (i) one algorithm against itself, 16 v 4")
for lay in ("RL-2", "RL-1"):
    try: D = json.load(open(f"{S}/a6_null_{lay}_s1.json"))
    except FileNotFoundError: continue
    T = json.load(open(f"{ROOT}/pilots/out/rev8_null_{lay.replace('-', '').lower()}.json"))["landscapes"]; names = sorted(D); env = [D[x]["env"] for x in names]; assert sorted(T) == names
    MS = (1, 2, 3, 5) if lay == "RL-1" else (1, 2, 3, 5, 10, 20, 30); print(f"\n== {lay}: {len(names)} landscapes")
    for n in (3, 5):
        g = lambda a, j=0: np.array([D[x]["cells"][f"null|16|4|{n}|{a}"][j] for x in names]); t = lambda a: np.array([T[x]["cells"][f"16|4|{n}"][a][0] for x in names])
        wn, wt = g("win_naive"), g("win_true"); cn = co.cluster_boot(wt, env)
        print(f"n = {n}: larger search reported ahead, median here {pc(np.median(wn))} ({100 * medmc(wn, g('win_naive', 1)):.2f}) main {pc(np.median(t('win_naive')))}; truly ahead here {pc(np.median(wt))} ({100 * medmc(wt, g('win_true', 1)):.2f}) [{pc(cn[1])}, {pc(cn[2])}] main {pc(np.median(t('win_true')))}; mean here {pc(wt.mean())}; range over landscapes {pc(wt.min())} to {pc(wt.max())}; max |here - main| per landscape {100 * np.abs(wt - t('win_true')).max():.2f} pts")
        cur = {m: g(f"win_true_T{m}") for m in MS}; ex = np.array([fit(MS, [cur[m][i] for m in MS])[0] for i in range(len(names))])
        line = "   truly ahead against a truth of m seeds (median): " + ", ".join(f"m={m}: {pc(np.median(cur[m]))}" for m in MS) + f" | 1/sqrt(m) extrapolation, median of per-landscape fits: {pc(np.median(ex))}"
        if lay == "RL-2":
            ex5 = np.array([fit((1, 2, 3, 5), [cur[m][i] for m in (1, 2, 3, 5)])[0] for i in range(len(names))]); line += f" (check: fitted on m <= 5 only {pc(np.median(ex5))}, measured at m = 30 {pc(np.median(cur[30]))})"
        print(line)
        fw = g("falsewin_naive"); fwc = g("falsewin_naive_coin") if f"null|16|4|{n}|falsewin_naive_coin" in D[names[0]]["cells"] else np.full(len(names), np.nan); print(f"   reported ahead but truly behind, median: ties excluded {pc(np.median(fw))}, ties by coin {pc(np.median(fwc))}, main {pc(np.median(t('falsewin_naive')))}; share of the reported gap that is inflation, median: here {np.median((g('d_naive') - g('d_true')) / g('d_naive')):.2f} main {np.median(t('gaperr_naive') / t('d_naive')):.2f}")
        s16 = np.array([D[x]["cells"][f"null|16|16|{n}|sig_naive"][0] for x in names]); t16 = np.array([T[x]["cells"][f"16|16|{n}"]["sig_naive"][0] for x in names]); print(f"   16 v 16 Welch significant, median: here {pc(np.median(s16))} main {pc(np.median(t16))}")

print("\n################ (h) tuned against a default")
for lay in ("RL-2", "RL-1"):
    try: D = json.load(open(f"{S}/a6_default_{lay}_s1.json"))
    except FileNotFoundError: continue
    T = json.load(open(f"{ROOT}/pilots/out/rev8_default_{lay.replace('-', '').lower()}.json"))["landscapes"]; names = sorted(D); env = [D[x]["env"] for x in names]; sp = np.array([D[x]["sd_pool"] for x in names]); print(f"\n== {lay}: {len(names)} landscapes")
    for a in ("q90", "q50", "q75", "q80_90", "q875_925", "q90_100", "p90_single", "q90_heldout"):
        for k, n in ((16, 3), (16, 5), (8, 3)):
            if a not in ("q90",) and k != 16: continue
            g = lambda nm, j=0: np.array([D[x]["cells"][f"{a}|{k}|{n}|{nm}"][j] for x in names]); dn, dt = g("d_naive"), g("d_true"); pos = dn > 0; share = (dn - dt) / np.where(pos, dn, np.nan)
            # MC s.e. of the median share: batches are not stored per landscape for the ratio, so propagate the s.e. of d_naive - d_true and of d_naive (delta method, treating them as independent: conservative)
            sn, st_ = g("d_naive", 1), g("d_true", 1); infl = g("infl_a") - g("infl_b"); s_share = np.abs(share) * np.sqrt((np.hypot(sn, st_) / np.maximum(np.abs(dn - dt), 1e-300)) ** 2 + (sn / np.maximum(np.abs(dn), 1e-300)) ** 2)
            ok = np.isfinite(share); mc = medmc(share[ok], np.minimum(s_share[ok], 10)); ci = co.cluster_boot(share[ok], np.array(env)[ok])
            line = f"{a:12s} best of {k} on {n}: positive mean reported improvement in {int(pos.sum())}/{len(names)}; share that is inflation, MEDIAN OF RATIOS here {np.nanmedian(share):.2f} (mc {mc:.2f}) [{ci[1]:.2f}, {ci[2]:.2f}]"
            if a in ("q90", "q50", "q75"):
                tg = lambda nm: np.array([T[x]["cells"][f"{a}|{k}|{n}"][nm][0] for x in names]); tdn = tg("d_naive"); tsh = np.where(tdn > 0, tg("gaperr_naive") / tdn, np.nan); line += f" main {np.nanmedian(tsh):.2f}"
            rm = 1 - np.median(dt / sp) / np.median(dn / sp); rs = (dn / sp - dt / sp).sum() / (dn / sp).sum(); rmean = np.nanmean(np.clip(share, -5, 5))
            line += f" | RATIO OF MEDIANS (1 - median true / median reported, pooled seed SDs) {rm:.2f} | ratio of sums over landscapes {rs:.2f} | quartiles of the per-landscape share {np.nanpercentile(share, 25):.2f} to {np.nanpercentile(share, 75):.2f}; min |reported| {np.min(np.abs(dn / sp)):.3f} SDs; landscapes with true mean improvement <= 0: {int((dt <= 0).sum())}"
            line += f" | reported {np.median(dn / sp):.2f}, true {np.median(dt / sp):.2f} pooled SDs; tuned reported ahead {pc(np.median(g('win_naive')))} truly {pc(np.median(g('win_true')))}"
            if a == "q90": line += f"; mean percentile rank (all-seed mean) of the winner {np.median(g('winner_pr')):.3f}"
            print(line)
