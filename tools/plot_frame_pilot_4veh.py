"""Plot the 4-vehicle frame pilot (merged JSON).

Same layout as plot_frame_pilot_multi.py, but every point is the mean over
the four unseen test vehicles; per-vehicle ranges are in the JSON/markdown.

Run from can_pilot/ after merge_frame_pilot_multi.py:
    python3 tools/plot_frame_pilot_4veh.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "results", "frame_pilot", "frame_pilot_4veh.json")
OUT_PNG = os.path.join(ROOT, "figures", "frame_pilot_4veh.png")
OUT_PDF = os.path.join(ROOT, "figures", "frame_pilot_4veh.pdf")
OUT_PAPER = os.path.join(ROOT, "figures", "frame_pilot_4veh_paper.pdf")

ORDER = ["inj10", "inj30", "inj50",
         "bf1q10", "bf1q30", "bf2q10", "bf2q30", "bf4q10", "bf4q30",
         "rep10", "rep30", "rep50"]
KIND = {k: ("inj" if k.startswith("inj")
            else "bf" if k.startswith("bf") else "rep") for k in ORDER}
STYLE = {
    "inj": dict(color="#2f5d9e", marker="o", label="injection"),
    "bf": dict(color="#c46a1b", marker="s", label="bit flip"),
    "rep": dict(color="#3a7d44", marker="^", label="replay"),
}


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 6.2), sharex=True)

    for k in ORDER:
        x = d["configs"][k]["erm"]["disp_med"]
        xa = x * 1.035  # AT shares the displacement; offset only for visibility
        st = STYLE[KIND[k]]
        ax1.scatter(x, d["configs"][k]["erm"]["auc_mean"], s=52, zorder=3,
                    facecolors=st["color"], edgecolors=st["color"],
                    marker=st["marker"])
        ax1.scatter(xa, d["configs"][k]["erm_at"]["auc_mean"], s=58, zorder=3,
                    facecolors="none", edgecolors=st["color"],
                    marker=st["marker"], linewidths=1.4)
        ax2.scatter(x, d["configs"][k]["erm"]["med_dlogit"], s=52, zorder=3,
                    facecolors=st["color"], edgecolors=st["color"],
                    marker=st["marker"])
        ax2.scatter(xa, d["configs"][k]["erm_at"]["med_dlogit"], s=58,
                    zorder=3, facecolors="none", edgecolors=st["color"],
                    marker=st["marker"], linewidths=1.4)

    ax1.text(6.6, 0.955, "injection r=10/30/50%", ha="right", va="center",
             fontsize=7.4, color="#333")
    ax1.text(6.4, 0.665, "replay q=10/30/50%", ha="right", va="center",
             fontsize=7.4, color="#333")
    ax2.text(6.6, 38, "injection r=10/30/50%", ha="right", va="center",
             fontsize=7.4, color="#333")
    ax2.text(6.3, 6.5, "replay q=10/30/50%", ha="right", va="center",
             fontsize=7.4, color="#333")

    ax1.axhline(0.5, color="k", ls="--", lw=1.0)
    ax1.set_ylim(0.45, 1.02)
    ax1.set_ylabel("Frame-level detection AUC")
    ax1.grid(alpha=0.25)
    ax1.set_title("Same displacement, different detection: frame-level "
                  "attacks on four unseen vehicles", fontsize=10.5)

    ax2.axhline(0.0, color="k", ls="--", lw=1.0)
    ax2.set_xscale("log")
    ax2.set_yscale("symlog", linthresh=1.0, linscale=1.0)
    ax2.set_ylim(-0.5, 120)
    ax2.set_xlabel("Median worst-node displacement in model space (sd)")
    ax2.set_ylabel(r"Median $\Delta$logit (attacked $-$ clean)")
    ax2.grid(alpha=0.25)

    handles = [plt.Line2D([], [], ls="", marker=STYLE[k]["marker"],
                          color=STYLE[k]["color"], label=STYLE[k]["label"])
               for k in ("inj", "bf", "rep")]
    handles += [
        plt.Line2D([], [], ls="", marker="o", color="#555", label="ERM"),
        plt.Line2D([], [], ls="", marker="o", markerfacecolor="none",
                   markeredgecolor="#555", label="ERM + FGSM-AT"),
    ]
    ax1.legend(handles=handles, fontsize=7.4, ncol=2, loc="upper left",
               frameon=True)
    fig.text(0.5, 0.030,
             "Mean over four unseen vehicles (impala, traverse, silverado, "
             "forester) x four held-out families; 5 seeds/method.",
             ha="center", fontsize=7.2)
    fig.text(0.5, 0.010,
             "Each point is one attack config averaged over vehicles, "
             "families and seeds; AT markers are offset slightly in x.",
             ha="center", fontsize=7.2)
    fig.subplots_adjust(left=0.11, right=0.97, top=0.90, bottom=0.13,
                        hspace=0.12)
    fig.savefig(OUT_PNG, dpi=230)
    fig.savefig(OUT_PDF)
    fig.savefig(OUT_PAPER)
    print("wrote", OUT_PNG, OUT_PDF, OUT_PAPER)


if __name__ == "__main__":
    main()
