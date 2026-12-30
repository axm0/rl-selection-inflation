"""Figure 3 of the paper: how often the reported order of two tuned winners is misordered or tied.

Plotting only. Panel (a) reads pilots/out/rev8b_ties_rl2.json (pilots/rev8b_ties.py: wrong / tied / right, no coin
for ties). Panels (b) and (c) read the saved pilots/out/rev8_pairs_*.json and rev8_null_*.json; the ARLBench points of
panel (b) come from rev8_pairs_rl1b.json, the seed split with fresh seeds that Table 6 uses. Style constants are those
of pilots/rev8_figures.py (orange = search-time score, blue = fresh seeds; datasets by marker shape in neutral ink),
drawn at the 6.5 in text width of the paper so that it is included unscaled.

Run from the repository root:  python -I paper1/figures/paper/figure3_rankings.py
Writes paper1/figures/paper/fig4_rankings.{pdf,png} and fig4_rankings_numbers.md (the numbers drawn), with the labels
of the result files (RL-1, RL-2, favoured, truly ahead). paper1/figures/paper/make_figures.py runs this script with
the labels of the paper and is what made the shipped files.
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[3]; OUT = ROOT / "pilots" / "out"; FIG = ROOT / "paper1" / "figures" / "paper"
WIDTH = 6.5
INK, INK2, GRID, AXIS = "#191919", "#666666", "#dddddd", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_T, ORANGE_T = "#cfe2f8", "#fcdccb"                      # tints of the same hues for the tie segments (hatched as well)
COLL = {"RL-1": dict(marker="o", ms=4.0, mfc="white", mec=INK, mew=0.8), "RL-2": dict(marker="s", ms=3.8, mfc="#4d4d4d", mec="white", mew=0.5)}
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5, "axes.labelsize": 7, "axes.titlesize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4,
    "legend.borderaxespad": 0.2, "legend.labelspacing": 0.3,
    "axes.linewidth": 0.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.2, "hatch.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300, "figure.dpi": 150, "axes.unicode_minus": True,
})
K1, K2, N = 16, 4, 3
NOTES = []


def jl(name): return json.load(open(OUT / f"{name}.json"))
def g(c, a): return c[a][0] if a in c else float("nan")
def panel(ax, letter, text): ax.set_title(f"{letter}  {text}", loc="left", fontsize=7, pad=4, color=INK, fontweight="bold")


def diag(ax, xlabel, ylabel, lo=0):
    ax.plot([lo, 100], [lo, 100], color=AXIS, lw=0.6, zorder=1); pad = (100 - lo) * 0.03; ax.set_xlim(lo - pad, 100 + pad); ax.set_ylim(lo - pad, 100 + pad); ax.set_aspect("equal")
    t = [0, 25, 50, 75, 100] if lo == 0 else list(range(lo, 101, 20)); ax.set_xticks(t); ax.set_yticks(t); ax.grid(True); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)


def pts(ax, coll, xs, ys):
    ax.plot(xs, ys, ls="none", zorder=3 if coll == "RL-1" else 2, label=f"{coll} ({len(xs)})", **COLL[coll])


def main():
    t2 = jl("rev8b_ties_rl2"); p2, p1 = jl("rev8_pairs_rl2"), jl("rev8_pairs_rl1b"); n2, n1 = jl("rev8_null_rl2"), jl("rev8_null_rl1")
    # explicit axes (inches): three boxes of equal height, the two scatter panels square, total width 6.5 in
    H, SQ, B = 2.08, 1.36, 0.43; fig = plt.figure(figsize=(WIDTH, H))
    axs = [fig.add_axes([x / WIDTH, B / H, w / WIDTH, SQ / H]) for x, w in ((1.17, 1.21), (3.01, SQ), (4.94, SQ))]

    # a: equal search sizes, RL-2, one row per environment; wrong and tied as separate stacked segments
    ax = axs[0]; P = t2["pairs"]; key = f"AB|{K1}|{K1}|{N}"; h = 0.30; gap = 0.6     # gap: white space between segments, in % points
    envs = sorted(P, key=lambda e: abs(g(P[e]["cells"][key], "d_true")) / P[e]["s_top_pair"]); rows = []
    for y, e in enumerate(envs):
        c = P[e]["cells"][key]
        for rep, col, tint, dy in (("naive", ORANGE, ORANGE_T, +0.18), ("fresh", BLUE, BLUE_T, -0.18)):
            w, t = 100 * g(c, f"wrong_{rep}"), 100 * g(c, f"tie_{rep}")
            ax.barh(y + dy, w, height=h, color=col, lw=0, zorder=3)
            if t >= 0.5: ax.barh(y + dy, max(t - gap, 0.1), left=w + gap, height=h, facecolor=tint, edgecolor=col, hatch="//////", lw=0, zorder=3)
        rows.append((e, P[e]["algA"], P[e]["algB"], abs(g(c, "d_true")) / P[e]["s_top_pair"], c))
    ax.set_yticks(range(len(envs))); ax.set_yticklabels([e.replace("_", " ").replace("continuous", "cont.") for e in envs]); ax.set_ylim(-0.6, len(envs) - 0.4); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.grid(True, axis="x"); ax.set_xlabel("share of comparisons (%)")
    ax.legend(handles=[Patch(facecolor=ORANGE, lw=0, label="search-time score"), Patch(facecolor=BLUE, lw=0, label="fresh-seed mean"),
                       Patch(facecolor="#8a8a8a", lw=0, label="solid: misordered"), Patch(facecolor="#ececec", edgecolor="#8a8a8a", hatch="//////", lw=0, label="hatched: tied")],
              loc="upper right", bbox_to_anchor=(1.06, 1.03), handlelength=1.6, handleheight=0.9, fontsize=6.5)
    panel(ax, "a", "Equal searches")
    NOTES.append(f"Panel a (RL-2, both algorithms best of {K1} on {N} seeds, R = {t2['R']:,} comparisons per environment; share of ALL comparisons, %, with Monte Carlo standard error from 20 batch means in brackets; environments ordered by the absolute true gap, smallest last as at the bottom of the panel). 'right' is the remainder and is not drawn; 'wrong, of ranked' = wrong / (1 - tied).\n\n"
                 "| Environment | Algorithms | abs. true gap, top-quarter seed SDs | search-time: wrong | search-time: tied | search-time: right | search-time: wrong, of ranked | fresh: wrong | fresh: tied | fresh: right | truths tied |\n|---|---|---|---|---|---|---|---|---|---|---|")
    f = lambda c, a: f"{100 * c[a][0]:.1f} ({100 * c[a][1]:.2f})"
    NOTES.extend(f"| {e} | {a} v {b} | {t:.2f} | {f(c, 'wrong_naive')} | {f(c, 'tie_naive')} | {f(c, 'right_naive')} | {f(c, 'wrong_given_ranked_naive')} | {f(c, 'wrong_fresh')} | {f(c, 'tie_fresh')} | {f(c, 'right_fresh')} | {f(c, 'tie_true')} |" for e, a, b, t, c in rows[::-1])
    cs = [r[4] for r in rows]; med = lambda a: 100 * float(np.median([c[a][0] for c in cs])); mean = lambda a: 100 * float(np.mean([c[a][0] for c in cs]))
    NOTES.append(f"\nOver the nine environments: search-time wrong, median {med('wrong_naive'):.1f}, mean {mean('wrong_naive'):.1f}; search-time tied, mean {mean('tie_naive'):.1f}; fresh wrong, median {med('wrong_fresh'):.1f}, mean {mean('wrong_fresh'):.1f}; fresh tied, mean {mean('tie_fresh'):.1f}. "
                 f"Largest Monte Carlo standard error of a drawn share: {100 * max(c[a][1] for c in cs for a in ('wrong_naive', 'tie_naive', 'wrong_fresh', 'tie_fresh')):.2f} points.")

    # b: unequal search sizes, both collections, one point per scenario (as rev8_figures.py)
    ax = axs[1]; diag(ax, "favoured truly ahead (%)", "favoured reported ahead (%)"); stats = {}
    for coll, d in (("RL-1", p1), ("RL-2", p2)):
        xs, ys = [], []
        for e, p in d["pairs"].items():
            for o in ("AB", "BA"):
                c = p["cells"][f"{o}|{K1}|{K2}|{N}"]; xs.append(100 * g(c, "win_true")); ys.append(100 * g(c, "win_naive"))
        pts(ax, coll, xs, ys); stats[coll] = (len(xs), float(np.mean(xs)), float(np.mean(ys)), int(np.sum(np.array(ys) > np.array(xs))))
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0)); panel(ax, "b", f"Larger search: {K1} v {K2}")
    NOTES.append(f"\nPanel b (RL-1 in its layout with fresh seeds, rev8_pairs_rl1b.json; exact ties are split evenly between ahead and behind, as in Table 6): favoured best of {K1}, baseline best of {K2}, {N} seeds.\n\n| Collection | scenarios | favoured truly ahead %, mean | favoured reported ahead %, mean | scenarios above the diagonal |\n|---|---|---|---|---|")
    NOTES.extend(f"| {c} | {s[0]} | {s[1]:.1f} | {s[2]:.1f} | {s[3]} |" for c, s in stats.items())

    # c: the same algorithm against itself (as rev8_figures.py)
    ax = axs[2]; diag(ax, "larger search truly ahead (%)", "larger search reported ahead (%)", lo=40); stats = {}
    for coll, d in (("RL-1", n1), ("RL-2", n2)):
        xs = [100 * g(p["cells"][f"{K1}|{K2}|{N}"], "win_true") for p in d["landscapes"].values()]; ys = [100 * g(p["cells"][f"{K1}|{K2}|{N}"], "win_naive") for p in d["landscapes"].values()]
        pts(ax, coll, xs, ys); stats[coll] = (len(xs), float(np.median(xs)), float(np.median(ys)), float(np.min(xs)), float(np.max(xs)))
    ax.axhline(100 * K1 / (K1 + K2), color=AXIS, lw=0.6, ls=(0, (3, 2)), zorder=1); ax.text(41, 100 * K1 / (K1 + K2) + 1.5, f"{K1} / ({K1} + {K2}) = 80%", fontsize=7, color=INK2, ha="left", va="bottom")
    ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0)); panel(ax, "c", f"Same algorithm: {K1} v {K2}")
    NOTES.append(f"\nPanel c (unchanged from rev8_fig1_rankings): one algorithm against itself, best of {K1} against best of {K2} on {N} seeds.\n\n| Collection | landscapes | larger search truly ahead %, median (range) | larger search reported ahead %, median |\n|---|---|---|---|")
    NOTES.extend(f"| {c} | {s[0]} | {s[1]:.1f} ({s[3]:.1f} to {s[4]:.1f}) | {s[2]:.1f} |" for c, s in stats.items())

    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"): fig.savefig(FIG / f"fig4_rankings.{ext}")       # no tight box: the page is exactly 6.5 in wide
    plt.close(fig)
    (FIG / "fig4_rankings_numbers.md").write_text("# Numbers drawn in fig4_rankings, Figure 3 of the paper (the files and keys keep the labels RL-1 and RL-2 for ARLBench and Risk-Aware ARLBench)\n\nWritten by `paper1/figures/paper/figure3_rankings.py` from `pilots/out/rev8b_ties_rl2.json` (panel a) and the saved `pilots/out/rev8_pairs_*.json`, `rev8_null_*.json` (panels b, c).\n\n" + "\n".join(NOTES) + "\n")
    print("wrote", FIG / "fig4_rankings.pdf")


if __name__ == "__main__":
    main()
