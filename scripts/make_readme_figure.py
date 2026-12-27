"""Summary figure of the README, drawn from the released tables.

    python scripts/make_readme_figure.py --tables results/tables --out results/figures/summary.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY = "#1F5FA8", "#D9730D", "#6B6B6B"
GROUP = {"CafeBERT": ORANGE, "PhoBERT": BLUE}
NAME = {"PhoBERT": "PhoBERT-base", "XLM-R": "XLM-R-base", "vELECTRA": "vELECTRA-base"}
OFFSET = {"PhoBERT": (8, 0), "XLM-R": (8, 0), "mBERT": (8, 0), "vELECTRA": (8, 0), "WikiBERT": (8, 3), "viBERT": (8, -6),
          "ViSoBERT": (8, -5), "DistilBERT": (0, 12), "CafeBERT": (-8, -12)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", default="results/tables")
    p.add_argument("--out", default="results/figures/summary.png")
    a = p.parse_args()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.24))

    d = pd.read_csv(f"{a.tables}/summary.csv")
    for r in d.itertuples():
        c = GROUP.get(r.model, GREY)
        x = r.tcc_seconds_mean / 60
        ax.errorbar(x, r.macro_f1_mean, yerr=r.macro_f1_sd, fmt="o", color=c, ms=7, capsize=2, lw=1)
        dx, dy = OFFSET[r.model]
        ax.annotate(NAME.get(r.model, r.model), (x, r.macro_f1_mean), (dx, dy), textcoords="offset points", color=c,
                    ha="right" if dx < 0 else "left" if dx else "center", va="center", fontweight="bold" if r.model in GROUP else "normal")
    ax.set_xlim(0, 170)
    ax.set_ylim(91.6, 94.8)
    ax.set_xlabel("Fine-tuning + test inference time per run (minutes, one A100)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("a  Macro-F1 against cost, nine encoders", loc="left", fontsize=10.5)
    ax.grid(color="#E6E6E6", lw=0.7)
    ax.set_axisbelow(True)

    g = json.load(open(f"{a.tables}/sensitivity_experiments_phobert.json"))["G3_temporal_trained_2019_2022"]
    keys = list(g)
    keys = [next(k for k in keys if y in k) for y in ("2022", "2023", "2024", "2025")]
    v = [100 * g[k]["macro_f1"] for k in keys]
    bx.plot(range(4), v, "o-", color=BLUE, ms=7, lw=1.6)
    for i, y in enumerate(v):
        bx.annotate(f"{y:.1f}", (i, y), (7, 7), textcoords="offset points", ha="left", color=BLUE)
    bx.set_xticks(range(4), ["2019–2022\n(same period)", "2023", "2024", "2025"])
    bx.set_xlim(-0.35, 3.55)
    bx.set_ylim(90, 94.4)
    bx.set_xlabel("Publication year of the test articles")
    bx.set_title("b  PhoBERT-base trained on 2019–2022 only", loc="left", fontsize=10.5)
    bx.grid(axis="y", color="#E6E6E6", lw=0.7)
    bx.set_axisbelow(True)
    fig.savefig(a.out, dpi=200, bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
