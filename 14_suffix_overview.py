"""
14_suffix_overview.py
Bar chart showing mean rank + mean log-probability of the target suffix token
across a representative prompt set for each of the four suffixes:
  Inflection : -ed, -ing
  Derivation : -ly, -ness

Output:
  figures/suffix_overview.png/pdf
  code/results/suffix_overview.json
"""
import torch
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

print("Loading Gemma-2-2b...")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gemma-2-2b", dtype=torch.float16)

ed_tok, ing_tok, ly_tok, ness_tok = 509, 574, 605, 1746

# Use the exact prompt sets from each pipeline
# (a) -ed: nonce stems with past coordinated context
nonce_stems = [
    "blick", "flimp", "snarp", "twick", "plarg",
    "breld", "sprill", "frunt", "dwing", "blort",
    "trusk", "glamp", "sneld", "plirk", "frumb",
    "brask", "spong", "twang", "clomb", "fleng",
    "crulb", "splaft", "prind", "trave", "skorp",
    "glint", "drunt", "splick", "gramp", "blund",
]
prompts_ed  = [f"Yesterday he walked and {s}" for s in nonce_stems]
prompts_ing = [f"He is walking and {s}"       for s in nonce_stems]

# (b) -ly / -ness: real adjective stems (matches pipeline 08 / 09)
adj_stems_ly = [
    "quick", "slow", "happy", "sad", "loud", "soft", "kind", "rude",
    "brave", "shy", "warm", "cold", "calm", "harsh", "bold", "weak",
    "smart", "dumb", "rich", "poor",
]
adj_stems_ness = [
    "happy", "kind", "sad", "good", "bad", "hard", "soft", "loud",
    "rude", "calm", "weak", "rich", "brave", "harsh", "bold", "shy",
    "warm", "cold", "slow", "smart",
]
prompts_ly   = [f"He is {a}" for a in adj_stems_ly]
prompts_ness = [f"His {a}"    for a in adj_stems_ness]

def evaluate(prompts, target_tok, label):
    ranks, logps = [], []
    for p in prompts:
        logits = model(p)[0, -1, :].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        sorted_idx = logits.argsort(descending=True)
        rank = (sorted_idx == target_tok).nonzero().item()
        ranks.append(rank)
        logps.append(log_probs[target_tok].item())
    return {
        "label": label,
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
        "mean_logp": float(np.mean(logps)),
        "se_logp": float(np.std(logps) / np.sqrt(len(logps))),
        "top1": int(sum(1 for r in ranks if r == 0)),
        "n": len(prompts),
        "ranks": ranks,
        "logps": logps,
    }

print("\nEvaluating each suffix...")
res_ed   = evaluate(prompts_ed,   ed_tok,   "-ed")
print(f"  -ed:   mean rank={res_ed['mean_rank']:.1f}  median={res_ed['median_rank']:.0f}  mean log-p={res_ed['mean_logp']:.3f}  top-1={res_ed['top1']}/{res_ed['n']}")
res_ing  = evaluate(prompts_ing,  ing_tok,  "-ing")
print(f"  -ing:  mean rank={res_ing['mean_rank']:.1f}  median={res_ing['median_rank']:.0f}  mean log-p={res_ing['mean_logp']:.3f}  top-1={res_ing['top1']}/{res_ing['n']}")
res_ly   = evaluate(prompts_ly,   ly_tok,   "-ly")
print(f"  -ly:   mean rank={res_ly['mean_rank']:.1f}  median={res_ly['median_rank']:.0f}  mean log-p={res_ly['mean_logp']:.3f}  top-1={res_ly['top1']}/{res_ly['n']}")
res_ness = evaluate(prompts_ness, ness_tok, "-ness")
print(f"  -ness: mean rank={res_ness['mean_rank']:.1f}  median={res_ness['median_rank']:.0f}  mean log-p={res_ness['mean_logp']:.3f}  top-1={res_ness['top1']}/{res_ness['n']}")

# ── Plot ─────────────────────────────────────────────────────
results = [res_ed, res_ing, res_ly, res_ness]
labels   = ["-ed", "-ing", "-ly", "-ness"]
groups   = ["Inflection", "Inflection", "Derivation", "Derivation"]
colors_g = {"Inflection": "#1f77b4", "Derivation": "#d62728"}
colors   = [colors_g[g] for g in groups]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.2))

# Left: median rank (lower is better, robust to outliers) - log scale
ranks = [r["median_rank"] for r in results]
bars1 = ax1.bar(labels, ranks, color=colors)
ax1.set_yscale("log")
ax1.set_ylabel("Median rank of target token (log scale)")
ax1.set_title("(a) Target-token rank")
ax1.axhline(1, color="grey", lw=0.5, ls="--")
for bar, v in zip(bars1, ranks):
    ax1.text(bar.get_x() + bar.get_width()/2, v * 1.1, f"{v:.1f}",
             ha="center", fontsize=9)

# Right: mean log-prob (higher is better) with SE error bars
logps   = [r["mean_logp"] for r in results]
ses     = [r["se_logp"]   for r in results]
bars2 = ax2.bar(labels, logps, color=colors, yerr=ses, capsize=4)
ax2.set_ylabel("Mean log-probability of target token")
ax2.set_title("(b) Target-token log-probability")
for bar, v in zip(bars2, logps):
    ax2.text(bar.get_x() + bar.get_width()/2, v + (-0.4 if v < 0 else 0.2),
             f"{v:+.2f}", ha="center", fontsize=9)

# Legend
import matplotlib.patches as mpatches
ax1.legend(handles=[
    mpatches.Patch(color=colors_g["Inflection"], label="Inflection"),
    mpatches.Patch(color=colors_g["Derivation"], label="Derivation"),
], loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig(FIGURES_DIR / "suffix_overview.png", dpi=150)
plt.savefig(FIGURES_DIR / "suffix_overview.pdf")
plt.close()
print(f"\nSaved {FIGURES_DIR / 'suffix_overview.png'}")

# ── Save JSON ────────────────────────────────────────────────
out = {
    "suffixes": [
        {"label":"-ed",   "group":"Inflection","mean_rank":res_ed["mean_rank"],   "median_rank":res_ed["median_rank"],   "mean_logp":res_ed["mean_logp"],   "se_logp":res_ed["se_logp"],   "top1":res_ed["top1"],   "n":res_ed["n"]},
        {"label":"-ing",  "group":"Inflection","mean_rank":res_ing["mean_rank"],  "median_rank":res_ing["median_rank"],  "mean_logp":res_ing["mean_logp"],  "se_logp":res_ing["se_logp"],  "top1":res_ing["top1"],  "n":res_ing["n"]},
        {"label":"-ly",   "group":"Derivation","mean_rank":res_ly["mean_rank"],   "median_rank":res_ly["median_rank"],   "mean_logp":res_ly["mean_logp"],   "se_logp":res_ly["se_logp"],   "top1":res_ly["top1"],   "n":res_ly["n"]},
        {"label":"-ness", "group":"Derivation","mean_rank":res_ness["mean_rank"], "median_rank":res_ness["median_rank"], "mean_logp":res_ness["mean_logp"], "se_logp":res_ness["se_logp"], "top1":res_ness["top1"], "n":res_ness["n"]},
    ],
    "templates": {
        "-ed":   "Yesterday he walked and {nonce}",
        "-ing":  "He is walking and {nonce}",
        "-ly":   "He is {adj}",
        "-ness": "His {adj}",
    },
    "n_prompts": {"-ed":30, "-ing":30, "-ly":20, "-ness":20},
}
with open(RESULTS_DIR / "suffix_overview.json", "w") as f:
    json.dump(out, f, indent=2)
print(f"Saved {RESULTS_DIR / 'suffix_overview.json'}")
print("Done.")
