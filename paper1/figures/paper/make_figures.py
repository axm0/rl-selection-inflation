"""The eleven figures of the paper (Figures 1 to 4 and S1 to S7). No analysis is run: the script reads saved outputs
under pilots/out/ and draws.

Run from any directory:  python -I -B paper1/figures/paper/make_figures.py
Writes the figure files (.pdf and .png) and fig4_rankings_numbers.md into paper1/figures/paper/.

The drawing functions are those of three earlier figure scripts, executed here with their label strings replaced by
the paper's terms (WORDS below) and sizes and text positions adjusted (LAYOUT and FIG3):
  paper1/figures/v4/make_figures_v4.py       Figures 1, 2, 4, S1 to S5 and S7
  paper1/figures/paper/figure3_rankings.py   Figure 3
  pilots/rev8_figures.py                     Figure S6
Figures 1 and S2 are drawn from the values of Table 2 (exact ranges for ARLBench, the longer run for Risk-Aware
ARLBench). The files keep the names of the earlier figure scripts:
  Figure 1  fig1_inflation_by_search_size      Figure S1  fig2_measured_vs_predicted
  Figure 2  fig3_report_error                  Figure S2  figS1_inflation_by_seeds
  Figure 3  fig4_rankings                      Figure S3  figS2_report_error_k4_k16
  Figure 4  fig5_seed_cost_by_budget           Figure S4  figS3_coverage_vs_seeds
                                               Figure S5  figS4_coverage_with_without_selection
                                               Figure S6  figS5_default
                                               Figure S7  figS7_seed_cost_return
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); os.chdir(ROOT)
V12 = "paper1/figures/paper"
NAMES = 'ENVNAME = {"brax_fast": "Brax Fast", "brax_halfcheetah": "Brax HalfCheetah", "cc_acrobot": "Acrobot", "cc_cartpole": "CartPole", "cc_mountain_car": "Mountain Car", "cc_continuous_mountain_car": "Cont. Mountain Car", "cc_pendulum": "Pendulum", "xland_four_rooms": "XLand Four Rooms", "xland_empty_random": "XLand Empty Random"}\nNAME = {"RL-1": "ARLBench", "RL-2": "Risk-Aware ARLBench"}\nLEGEND = {"RL-1": "ARLBench", "RL-2": "Risk-Aware\\nARLBench"}\n'
WORDS = [("favoured truly ahead (%)", "ahead on held-out seeds (%)"), ("favoured reported ahead (%)", "larger search reported ahead (%)"),
         ("larger search truly ahead (%)", "ahead on held-out seeds (%)"), ("tuned truly ahead (%)", "tuned ahead on held-out seeds (%)"),
         ("flagged landscape", "zero-error-bar landscape"), ("RL-2, median", "data, median"),
         ('label=f"{coll} ({len(xs)})"', 'label=f"{LEGEND.get(coll, coll)} ({len(xs)})"'),
         ('ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0))', 'ax.legend(loc="lower right", bbox_to_anchor=(1.03, 0.0), fontsize=6.2, labelspacing=0.35)'), ("tag(ax, coll)", "tag(ax, NAME.get(coll, coll), above=True)"),
         # the line at m = n was hidden under the axis edge and the grid; the axis words; the band; the environment names; the label in panel c
         ('ax.axvline(n, color=MUTED, lw=0.5, ls=":", zorder=0)', 'ax.axvline(n, color=INK, lw=1.0, ls=":", zorder=2)'),
         ("without\\n(unused seeds)", "without\\n(fresh seeds)"), ("budget (full training runs)", "budget (runs)"),
         ("ax.fill_between(g, g / 1.25, g * 1.25,", "ax.fill_between(g, g / 1.2, g / 0.8,"), ("equal (band: within 25%)", "equal (band: within 20%)"),
         ('[e.replace("_", " ").replace("continuous", "cont.") for e in envs]', "[ENVNAME.get(e, e) for e in envs]"),
         # Figure 2 (panel names above the axes, wider and lower, darker thin lines); "normal simulations" in the legends; Figure 4 in two parts
         ('tag(ax, f"search on {n} seeds")', 'tag(ax, f"search on {n} seeds", above=True)'),
         ('fig, axs = plt.subplots(1, 2, figsize=(W1, 2.2), sharey=True); ms = (3, 5, 10, 15)', 'fig, axs = plt.subplots(1, 2, figsize=(5.0, 2.0), sharey=True); ms = (3, 5, 10, 15)'),
         ('for row in F: ax.plot(mm, row, color=BLUE, lw=0.35, alpha=0.3, zorder=1)', 'for row in F: ax.plot(mm, row, color=BLUE, lw=0.45, alpha=0.6, zorder=1)'),
         ('label="normal data")', 'label="normal simulations")'), ('label="normal data (median)")', 'label="normal simulations (median)")'), ('"normal data"', '"normal simulations"'),
         ('def fig5(C):', 'def fig5(C, UNITS=(("sd", "return, top-quarter seed SDs"), ("rank", "percentile rank")), OUTNAME="fig5_seed_cost_by_budget"):'),
         ('fig, axs = plt.subplots(2, 2, figsize=(W1, 3.7), sharex=True, sharey="row")', 'fig, axs = plt.subplots(len(UNITS), 2, figsize=(W1, 3.7 if len(UNITS) == 2 else 2.05), sharex=True, sharey="row", squeeze=False)'),
         ('for i, (u, lab) in enumerate((("sd", "return, top-quarter seed SDs"), ("rank", "percentile rank"))):', 'for i, (u, lab) in enumerate(UNITS):'),
         ('fig.supxlabel("budget (runs)", fontsize=7, x=0.56, y=0.03)', 'fig.supxlabel("budget (runs)", fontsize=7, x=0.56, y=0.03 if len(UNITS) == 2 else -0.04)'),
         ('bbox_to_anchor=(0.54, 0.965), handlelength=1.8, columnspacing=0.9)\n    save(fig, "fig5_seed_cost_by_budget", ["pilots/out/rev7_seedcost.json"])', 'bbox_to_anchor=(0.54, 0.965 if len(UNITS) == 2 else 1.08), handlelength=1.8, columnspacing=0.9)\n    save(fig, OUTNAME, ["pilots/out/rev7_seedcost.json"])'),
         # the legend of the scatter of measured against predicted inflation lay over the panel names
         ('loc="upper center", ncol=3, bbox_to_anchor=(0.54, 0.99), handlelength=1.6, columnspacing=0.9, handletextpad=0.4)', 'loc="upper center", ncol=3, bbox_to_anchor=(0.54, 1.09), handlelength=1.6, columnspacing=0.9, handletextpad=0.4)'),
         ('ax.text(41, 100 * K1 / (K1 + K2) + 1.5, f"{K1} / ({K1} + {K2}) = 80%", fontsize=7, color=INK2, ha="left", va="bottom")', 'ax.text(41, 98, f"dashed: {K1}/({K1}+{K2}) = 80%", fontsize=6.2, color=INK2, ha="left", va="top")')]


# Layout: axis names clear of the tick labels (Figures 1, 2, 4, S2), and the panel names of Figure S3 above the axes
LAYOUT = [('fig.supxlabel("configurations searched, k", fontsize=7, x=0.56, y=-0.03)', 'fig.supxlabel("configurations searched, k", fontsize=7, x=0.56, y=-0.055)'),
          ('fig.supxlabel("seeds per configuration, n", fontsize=7, x=0.56, y=-0.03)', 'fig.supxlabel("seeds per configuration, n", fontsize=7, x=0.56, y=-0.06)'),
          ('fig.supxlabel("fresh seeds for the winner, m", fontsize=7, x=0.56, y=-0.03)', 'fig.supxlabel("fresh seeds for the winner, m", fontsize=7, x=0.56, y=-0.065)'),
          ('y=0.03 if len(UNITS) == 2 else -0.04)', 'y=0.03 if len(UNITS) == 2 else -0.07)'),
          ('tag(axs[i, j], f"best of {k} on {n} seeds")', 'tag(axs[i, j], f"best of {k} on {n} seeds", above=True)'),
          ('bbox_to_anchor=(0.52, 0.96)', 'bbox_to_anchor=(0.52, 0.98)'), ('bbox_to_anchor=(0.54, 1.04), handlelength=1.8', 'bbox_to_anchor=(0.54, 1.075), handlelength=1.8')]
# Figure 3: drawn taller and included at the full text width, with larger lettering; axis names on two lines
FIG3 = [('H, SQ, B = 2.08, 1.36, 0.43', 'H, SQ, B = 2.46, 1.31, 0.56'), ('((1.17, 1.21), (3.01, SQ), (4.94, SQ))', '((1.28, 1.00), (3.00, SQ), (5.05, SQ))'),
        ('ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)', 'ax.set_xlabel(xlabel.replace(" seeds", "\\nseeds")); ax.set_ylabel(ylabel.replace("search ", "search\\n"))'),
        ('"axes.labelsize": 7,', '"axes.labelsize": 7.8,'), ('"xtick.labelsize": 7, "ytick.labelsize": 7,', '"xtick.labelsize": 7.5, "ytick.labelsize": 7.5,'),
        ('loc="left", fontsize=7, pad=4', 'loc="left", fontsize=8.2, pad=5'), ('f"Larger search: {K1} v {K2}"', '"Larger search"'), ('f"Same algorithm: {K1} v {K2}"', '"Same algorithm"'),
        ('ax.set_xlabel("share of comparisons (%)")', 'ax.set_xlabel("share of\\ncomparisons (%)")'),
        ('bbox_to_anchor=(1.06, 1.03), handlelength=1.6, handleheight=0.9, fontsize=6.5)', 'bbox_to_anchor=(0.995, 1.0), ncol=4, handlelength=1.6, handleheight=0.9, fontsize=7.5, columnspacing=1.6)'),
        ('bbox_to_anchor=(1.03, 0.0), fontsize=6.2, labelspacing=0.35)', 'bbox_to_anchor=(1.03, 0.0), fontsize=7, labelspacing=0.3, handletextpad=0.1, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.1)'),
        ('fontsize=6.2, color=INK2, ha="left", va="top")', 'fontsize=7, color=INK2, ha="left", va="top")'), ('f"dashed: {K1}/({K1}+{K2}) = 80%"', '"dashed: 80%"'),
        ('ax.legend(handles=[Patch(facecolor=ORANGE', 'fig.legend(handles=[Patch(facecolor=ORANGE'), ('label="solid: misordered"', 'label="solid bar: misordered"'), ('label="hatched: tied"', 'label="hatched bar: tied"')]


def source(path, extra=()):
    s = open(path, encoding="utf-8").read()
    for a, b in list(WORDS) + LAYOUT + list(extra):
        s = s.replace(a, b)
    return NAMES + s


def run(path, extra, call):
    ns = {"__name__": "figure_script", "__file__": os.path.join(ROOT, path)}
    exec(compile(source(path, extra), path, "exec"), ns); call(ns)


# Figures 1, 2, 3, 5, S1 to S4: the v4 script saves under its own file names; rename to the figure numbers
RENAME = {"fig1_measured_vs_predicted": "fig2_measured_vs_predicted", "fig2_inflation_by_search_size": "fig1_inflation_by_search_size", "fig3_report_error": "fig3_report_error",
          "fig5_seed_cost_by_budget": "fig5_seed_cost_by_budget", "figS2_inflation_by_seeds": "figS1_inflation_by_seeds", "figS3_report_error_k4_k16": "figS2_report_error_k4_k16",
          "fig4_coverage_vs_seeds": "figS3_coverage_vs_seeds", "figS4_coverage_with_without_selection": "figS4_coverage_with_without_selection", "figS7_seed_cost_return": "figS7_seed_cost_return"}


def call_v4(ns):
    import json
    J = lambda n: json.load(open(os.path.join("pilots/out", n)))
    old_save = ns["save"]; ns["HERE"] = V12
    ns["save"] = lambda fig, name, sources: old_save(fig, RENAME[name], sources)
    I, R, C = J("rev7_inflation_rl12.json"), J("rev6_reporting.json"), J("rev7_seedcost.json")
    # Figures 1 and S2 from the values of Table 2 (exact ranges; Risk-Aware ARLBench from the longer run)
    import numpy as np
    E = J("rev14_arlbench_exact.json"); P13 = J("rev13_precise.json")["per_landscape"]
    for k in (4, 8, 16, 64):
        for n in (1, 2, 3, 4, 5):
            key = f"k{k}_n{n}"; a = E["cells"][key]; b = E["risk_aware_ranges"][key]
            I["summary"][f"RL-1|{key}"]["meas_median"] = [a["median"], a["lo"], a["hi"]]; I["summary"][f"RL-2|{key}"]["meas_median"] = [b["median"], b["lo"], b["hi"]]
            if key in P13[0]["cells"]: I["summary"][f"RL-2|{key}"]["formula_median"] = float(np.median([r["cells"][key]["formula"] for r in P13]))      # 1, 3 and 5 seeds; 2 and 4 seeds keep the shorter run
    for f, a in (("fig1", I), ("fig2", I), ("figS2", I), ("fig3", R), ("figS3", R), ("fig4", R), ("figS4", R)): ns[f](a)
    ns["fig5"](C, UNITS=(("rank", "percentile rank"),), OUTNAME="fig5_seed_cost_by_budget"); ns["fig5"](C, UNITS=(("sd", "return, top-quarter seed SDs"),), OUTNAME="figS7_seed_cost_return")


run("paper1/figures/v4/make_figures_v4.py", (), call_v4)
run("paper1/figures/paper/figure3_rankings.py", FIG3, lambda ns: ns["main"]())


def call_s5(ns):
    from pathlib import Path
    ns["FIG"] = Path(V12); old = ns["save"]
    ns["save"] = lambda fig, stem: old(fig, "figS5_default")
    ns["fig2"]()


run("pilots/rev8_figures.py", (), call_s5)
print("done:", sorted(f for f in os.listdir(V12) if f.endswith(".png")))
