"""
make_figures.py
Regenerate ALL paper figures from saved JSON results with a single
uniform style: same fonts, same figure sizes, same colors, same DPI.

Reads:  code/results/*.json
Writes: figures/*.png  (overwrites)

Run on CPU; no model needed.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

ROOT = Path(__file__).resolve().parent.parent
RES  = ROOT / "code" / "results"
FIG  = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ── Uniform style ───────────────────────────────────────────
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10,
    "axes.titleweight": "regular",
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Uniform figure dimensions (inches)
W_BAR   = 5.5   # bar/line plots
H_BAR   = 3.0
W_HEAT  = 3.8   # heatmaps
H_HEAT  = 5.6

# Colors per suffix
COL = {
    "-ed":   "#1f77b4",
    "-ly":   "#d62728",
    "-ness": "#2ca02c",
    "-ing":  "#9467bd",
    "random":"#888888",
}

N_LAYERS = 26
N_HEADS  = 8


def _save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print(f"  wrote {name}.png")


# ── Helpers ─────────────────────────────────────────────────
def bar_pair(arr_a, arr_b, lab_a, lab_b, ylabel, title, fname):
    xs = np.arange(N_LAYERS)
    fig, ax = plt.subplots(figsize=(W_BAR, H_BAR))
    ax.bar(xs - 0.2, arr_a, width=0.4, label=lab_a, color=COL[lab_a],
           edgecolor="white", linewidth=0.3)
    ax.bar(xs + 0.2, arr_b, width=0.4, label=lab_b, color=COL[lab_b],
           edgecolor="white", linewidth=0.3)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(0, N_LAYERS, 4))
    ax.set_xlim(-1, N_LAYERS)
    ax.set_title(title)
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, fname)


def line_pair(arr_a, arr_b, lab_a, lab_b, ylabel, title, fname):
    xs = np.arange(N_LAYERS)
    fig, ax = plt.subplots(figsize=(W_BAR, H_BAR))
    ax.plot(xs, arr_a, "-o", label=lab_a, color=COL[lab_a],
            markersize=3.5, linewidth=1.4)
    ax.plot(xs, arr_b, "-o", label=lab_b, color=COL[lab_b],
            markersize=3.5, linewidth=1.4)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(0, N_LAYERS, 4))
    ax.set_xlim(-1, N_LAYERS)
    ax.set_title(title)
    ax.legend(loc="best", frameon=False)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, fname)


def heatmap(arr, title, fname):
    arr = np.asarray(arr)
    # Clip colour range at the 95th percentile of |values| so a single
    # outlier (e.g. layer-0 head, last-layer head) does not flatten the rest.
    vmax = float(np.percentile(np.abs(arr), 95))
    if vmax == 0:
        vmax = float(np.max(np.abs(arr))) or 1.0
    fig, ax = plt.subplots(figsize=(W_HEAT, H_HEAT))
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                   aspect="auto", interpolation="nearest")
    ax.set_xlabel("Head")
    ax.set_ylabel("Layer")
    ax.set_xticks(range(N_HEADS))
    ax.set_yticks(range(0, N_LAYERS, 4))
    ax.set_title(title)
    ax.grid(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    fig.tight_layout()
    _save(fig, fname)


def ablation_bars(values, labels, colors, title, fname, ylabel="Logit drop (positive = disruption)"):
    fig, ax = plt.subplots(figsize=(W_BAR, H_BAR))
    bars = ax.bar(range(len(values)), values, color=colors,
                  edgecolor="white", linewidth=0.4)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    # add headroom so value labels never collide with the title
    ymin, ymax = ax.get_ylim()
    yrange = ymax - ymin
    ax.set_ylim(ymin - 0.10 * yrange, ymax + 0.18 * yrange)
    ymin, ymax = ax.get_ylim()
    pad = 0.03 * (ymax - ymin)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                v + (pad if v >= 0 else -pad),
                f"{v:+.2f}", ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=8)
    fig.tight_layout()
    _save(fig, fname)


# ─────────────────────────────────────────────────────────────
# 1. Suffix overview
# ─────────────────────────────────────────────────────────────
def fig_suffix_overview():
    d = json.load(open(RES / "suffix_overview.json"))
    items = d["suffixes"]
    labels = [it["label"] for it in items]
    means  = [it["mean_logp"] for it in items]
    ses    = [it["se_logp"]   for it in items]
    colors = [COL[lab] for lab in labels]

    fig, ax = plt.subplots(figsize=(W_BAR, H_BAR))
    xs = np.arange(len(labels))
    bars = ax.bar(xs, means, yerr=ses, color=colors,
                  edgecolor="white", linewidth=0.4,
                  capsize=4, error_kw=dict(lw=0.8, capthick=0.8))
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_ylabel(r"Mean $\log P(\mathrm{suffix}\mid\mathrm{context})$")
    ax.set_title("Baseline suffix predictability (nonce / real stems)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                m - 0.6, f"{m:.2f}", ha="center", va="top",
                color="white", fontsize=8, fontweight="bold")
    fig.tight_layout()
    _save(fig, "suffix_overview")


# ─────────────────────────────────────────────────────────────
# 2. ed / ly  (from final_results.json)
# ─────────────────────────────────────────────────────────────
def fig_ed_ly():
    d = json.load(open(RES / "final_results.json"))
    p1 = d["phase1"]
    bar_pair(p1["attn_ed"], p1["attn_ly"], "-ed", "-ly",
             "Attn DLA",
             f"Layer Attn DLA: -ed vs -ly  (r={p1['attn_corr']:.2f})",
             "layer_dla_attn")
    bar_pair(p1["mlp_ed"],  p1["mlp_ly"],  "-ed", "-ly",
             "MLP DLA",
             f"Layer MLP DLA: -ed vs -ly  (r={p1['mlp_corr']:.2f})",
             "layer_dla_mlp")

    p2 = d["phase2"]
    line_pair(p2["recovery_ed"], p2["recovery_ly"], "-ed", "-ly",
              "Patching recovery",
              f"Activation patching: -ed vs -ly  (r={p2['corr']:.2f})",
              "patching_recovery")

    p3 = d["phase3"]
    heatmap(p3["head_ed"], "Headwise DLA \u2192 -ed (nonce)",
            "headwise_dla_nonce_ed")
    heatmap(p3["head_ly"], "Headwise DLA \u2192 -ly (nonce)",
            "headwise_dla_nonce_ly")

    p4 = d["phase4"]
    vals = [
        p4["ablate_ed"]["drop_ed"],
        p4["ablate_ed"]["drop_ly"],
        p4["ablate_ly"]["drop_ed"],
        p4["ablate_ly"]["drop_ly"],
    ]
    labels = ["Ablate ed-sel\n→ -ed", "Ablate ed-sel\n→ -ly",
              "Ablate ly-sel\n→ -ed", "Ablate ly-sel\n→ -ly"]
    colors = [COL["-ed"], COL["-ly"], COL["-ed"], COL["-ly"]]
    ablation_bars(vals, labels, colors,
                  "Selective-head ablation: -ed vs -ly",
                  "ablation_impact")


# ─────────────────────────────────────────────────────────────
# 3. ed / ness  (from ness_results.json)
# ─────────────────────────────────────────────────────────────
def fig_ed_ness():
    d = json.load(open(RES / "ness_results.json"))["ness_pair"]
    p1 = d["phase1"]
    bar_pair(p1["attn_ed"], p1["attn_ness"], "-ed", "-ness",
             "Attn DLA",
             f"Layer Attn DLA: -ed vs -ness  (r={p1['attn_corr']:.2f})",
             "layer_dla_ness_attn")
    bar_pair(p1["mlp_ed"],  p1["mlp_ness"],  "-ed", "-ness",
             "MLP DLA",
             f"Layer MLP DLA: -ed vs -ness  (r={p1['mlp_corr']:.2f})",
             "layer_dla_ness_mlp")

    p3 = d["phase3"]
    heatmap(p3["head_ed"],   "Headwise DLA \u2192 -ed (ness pipeline)",
            "headwise_dla_ness_ed")
    heatmap(p3["head_ness"], "Headwise DLA \u2192 -ness (nonce)",
            "headwise_dla_ness_ness")

    p4 = d["phase4"]
    vals = [
        p4["ablate_ed"]["drop_ed"],
        p4["ablate_ed"]["drop_ness"],
        p4["ablate_ness"]["drop_ed"],
        p4["ablate_ness"]["drop_ness"],
    ]
    labels = ["Ablate ed-sel\n→ -ed", "Ablate ed-sel\n→ -ness",
              "Ablate ness-sel\n→ -ed", "Ablate ness-sel\n→ -ness"]
    colors = [COL["-ed"], COL["-ness"], COL["-ed"], COL["-ness"]]
    ablation_bars(vals, labels, colors,
                  "Selective-head ablation: -ed vs -ness",
                  "ablation_impact_ness")


# ─────────────────────────────────────────────────────────────
# 4. ed / ing  (from ing_results.json — after rerun)
# ─────────────────────────────────────────────────────────────
def fig_ed_ing():
    d = json.load(open(RES / "ing_results.json"))
    if "attn_ed" not in d.get("phase1", {}):
        print("  [skip ed/ing] ing_results.json has no per-layer arrays yet — "
              "rerun 13_ing_pipeline.py first.")
        return
    p1 = d["phase1"]
    bar_pair(p1["attn_ed"], p1["attn_ing"], "-ed", "-ing",
             "Attn DLA",
             f"Layer Attn DLA: -ed vs -ing  (r={p1['attn_corr']:.2f})",
             "layer_dla_ing_attn")
    bar_pair(p1["mlp_ed"],  p1["mlp_ing"],  "-ed", "-ing",
             "MLP DLA",
             f"Layer MLP DLA: -ed vs -ing  (r={p1['mlp_corr']:.2f})",
             "layer_dla_ing_mlp")

    p2 = d["phase2"]
    if "recovery_ed" in p2:
        line_pair(p2["recovery_ed"], p2["recovery_ing"], "-ed", "-ing",
                  "Patching recovery",
                  f"Activation patching: -ed vs -ing  (r={p2['corr']:.2f})",
                  "patching_recovery_ing")

    p3 = d["phase3"]
    if "head_ed" in p3:
        heatmap(p3["head_ed"],  "Headwise DLA \u2192 -ed (ing pipeline)",
                "headwise_dla_ing_ed")
        heatmap(p3["head_ing"], "Headwise DLA \u2192 -ing (nonce)",
                "headwise_dla_ing_ing")

    p4 = d["phase4"]
    z = p4.get("ablation_zero") or {"ablate_ed":  {"drop_ed": p4.get("ablate_ed", {}).get("drop_ed"),
                                                    "drop_ing": p4.get("ablate_ed", {}).get("drop_ing")},
                                     "ablate_ing": {"drop_ed": p4.get("ablate_ing", {}).get("drop_ed"),
                                                    "drop_ing": p4.get("ablate_ing", {}).get("drop_ing")}}
    vals = [
        z["ablate_ed"]["drop_ed"],
        z["ablate_ed"]["drop_ing"],
        z["ablate_ing"]["drop_ed"],
        z["ablate_ing"]["drop_ing"],
    ]
    labels = ["Ablate ed-sel\n→ -ed", "Ablate ed-sel\n→ -ing",
              "Ablate ing-sel\n→ -ed", "Ablate ing-sel\n→ -ing"]
    colors = [COL["-ed"], COL["-ing"], COL["-ed"], COL["-ing"]]
    ablation_bars(vals, labels, colors,
                  "Selective-head ablation: -ed vs -ing",
                  "ablation_impact_ing")


# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Rendering uniform figures...")
    fig_suffix_overview()
    fig_ed_ly()
    fig_ed_ness()
    fig_ed_ing()
    print("Done.")
