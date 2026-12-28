"""Generate figures from results/can_results.json.

Run after run_all.py:
    python3 plots.py
Figures are written to results/figs/.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "results"
FIGS = f"{OUT}/figs"
os.makedirs(FIGS, exist_ok=True)

with open(f"{OUT}/can_results.json") as f:
    R = json.load(f)

VEH = ["A", "B", "C", "D"]
METHODS = ["mlp", "gcn", "gcn_id"]
LABEL = {"mlp": "MLP", "gcn": "GCN", "gcn_id": "GCN+ID"}
COLORS = {"mlp": "#4C72B0", "gcn": "#DD8452", "gcn_id": "#55A868"}


def _grouped(ax, values, title, ylabel):
    x = np.arange(len(VEH))
    w = 0.26
    for i, m in enumerate(METHODS):
        ax.bar(x + (i - 1) * w, values[m], w, label=LABEL[m],
               color=COLORS[m])
    ax.set_xticks(x)
    ax.set_xticklabels(VEH)
    ax.set_xlabel("test vehicle")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center")
    ax.grid(axis="y", alpha=0.3)


# ---- Fig 1: cross-vehicle domain generalisation ---------------------------- #
cv = R["cross_vehicle"]["methods"]
auc = {m: [cv[m]["targets"][v]["auc"] for v in VEH] for m in METHODS}
f1o = {m: [cv[m]["targets"][v]["f1_oracle"] for v in VEH] for m in METHODS}
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
_grouped(axes[0], auc, "Cross-vehicle AUC (source = A)", "AUC")
_grouped(axes[1], f1o, "Cross-vehicle F1 @ oracle threshold", "F1")
fig.tight_layout()
fig.savefig(f"{FIGS}/fig1_cross_vehicle.png", dpi=150)
plt.close(fig)

# ---- Fig 2: federated learning on unseen vehicle D ------------------------ #
fed = R["federated"]["methods"]
names = ["local_only", "centralized", "fedavg", "fedavg_dann"]
disp = ["Local only", "Centralised", "FedAvg", "FedAvg+DANN"]
fed_auc = [fed[n]["auc_on_D_mean"] if n == "local_only" else fed[n]["auc"]
           for n in names]
fed_f1 = [fed[n]["f1_on_D_mean"] if n == "local_only" else fed[n]["f1_oracle"]
          for n in names]
x = np.arange(len(names))
fig, ax = plt.subplots(figsize=(7, 3.8))
w = 0.38
ax.bar(x - w / 2, fed_auc, w, label="AUC", color="#4C72B0")
ax.bar(x + w / 2, fed_f1, w, label="F1 (oracle)", color="#DD8452")
for i, (a, f) in enumerate(zip(fed_auc, fed_f1)):
    ax.text(i - w / 2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
    ax.text(i + w / 2, f + 0.01, f"{f:.2f}", ha="center", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels(disp)
ax.set_ylabel("score on unseen vehicle D")
ax.set_title("Federated learning vs. centralised (D held out)")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig2_federated.png", dpi=150)
plt.close(fig)

# ---- Fig 3: adversarial robustness ---------------------------------------- #
adv = R["adversarial"]
attacks = adv["attacks"]
std = adv["methods"]["standard"]
rob = adv["methods"]["adversarial"]
xs = np.arange(len(attacks))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, key, ylabel in [(axes[0], "auc", "AUC"),
                        (axes[1], "f1", "F1")]:
    ax.plot(xs, [std[a][key] for a in attacks], "o-",
            label="standard training", color="#C44E52")
    ax.plot(xs, [rob[a][key] for a in attacks], "s-",
            label="adversarial training", color="#4C72B0")
    ax.set_xticks(xs)
    ax.set_xticklabels(attacks, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"{ylabel} under feature-space attacks")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig3_adversarial.png", dpi=150)
plt.close(fig)

# ---- Fig 4: per-attack recall on unseen D --------------------------------- #
sources = {
    "GCN (A→D)": cv["gcn"]["targets"]["D"]["per_attack_recall_oracle"],
    "Centralised": fed["centralized"]["per_attack_recall_oracle"],
    "FedAvg": fed["fedavg"]["per_attack_recall_oracle"],
}
atk = [a for a in sources["Centralised"]]
x = np.arange(len(atk))
w = 0.26
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, (name, vals) in enumerate(sources.items()):
    ax.bar(x + (i - 1) * w, [vals[a] or 0 for a in atk], w, label=name)
ax.set_xticks(x)
ax.set_xticklabels(atk)
ax.set_ylabel("recall @ oracle threshold")
ax.set_title("Per-attack detection on unseen vehicle D")
ax.set_ylim(0, 1.05)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig4_per_attack.png", dpi=150)
plt.close(fig)

# ---- Fig 5: lightweight --------------------------------------------------- #
lw = R["lightweight"]
kinds = ["mlp", "gcn", "gcn_id"]
params = [lw[k]["params"] for k in kinds]
lat = [lw[k]["latency_ms_per_window"] for k in kinds]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].bar(kinds, params, color="#4C72B0")
for i, p in enumerate(params):
    axes[0].text(i, p + 150, str(p), ha="center", fontsize=8)
axes[0].set_ylabel("trainable parameters")
axes[0].set_title("Model size")
axes[0].set_ylim(0, max(params) * 1.15)
axes[0].grid(axis="y", alpha=0.3)
axes[1].bar(kinds, lat, color="#55A868")
for i, t in enumerate(lat):
    axes[1].text(i, t + 0.004, f"{t:.3f}", ha="center", fontsize=8)
axes[1].set_ylabel("ms / window (CPU)")
axes[1].set_title("Single-window latency")
axes[1].set_ylim(0, max(lat) * 1.2)
axes[1].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(f"{FIGS}/fig5_lightweight.png", dpi=150)
plt.close(fig)

print(f"[plots] wrote 5 figures to {FIGS}/")
