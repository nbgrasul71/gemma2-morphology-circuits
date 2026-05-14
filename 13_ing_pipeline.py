"""
13_ing_pipeline.py
Full 4-phase pipeline for the inflection/inflection within-type comparison:
-ed (past tense) vs -ing (progressive).

This is the *within-inflection* control. Theory predicts that two inflectional
suffixes should share MORE heads than an inflectional / derivational pair.

Templates (matched to the -ed setup wherever possible):
  Phase 1 (real, layer DLA):
      -ed   : bare verb stem,           e.g. "walk"
      -ing  : "He is walking and {v}",  with real verb stems
  Phase 2-4 (nonce, coordinated):
      -ed   : "Yesterday he walked and {nonce}"
      -ing  : "He is walking and {nonce}"

Outputs:
  code/results/ing_results.json
  figures/layer_dla_ing_attn.png, layer_dla_ing_mlp.png
  figures/headwise_dla_ing_ed.png, headwise_dla_ing_ing.png
  figures/patching_recovery_ing.png
  figures/ablation_impact_ing.png
"""
import torch
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import pearsonr

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR = Path(__file__).parent.parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# ── Load model ──────────────────────────────────────────────
print("Loading Gemma-2-2b with TransformerLens...")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gemma-2-2b", dtype=torch.float16)
device = model.cfg.device
n_layers = model.cfg.n_layers
n_heads = model.cfg.n_heads
print(f"  n_layers={n_layers}, n_heads={n_heads}")

ed_tok = 509     # 'ed'
ing_tok = 574    # 'ing'
ly_tok = 605     # 'ly'  (for cross-pair)
ness_tok = 1746  # 'ness'(for cross-pair)

# ── Prompts ─────────────────────────────────────────────────
# Real-word verb stems (Phase 1 layer-DLA), same as -ed/-ness pipelines
prompts_ed_bare = [
    "walk", "climb", "talk", "jump", "laugh",
    "push", "pull", "shout", "scream", "cook",
    "clean", "paint", "sketch", "twist", "march",
    "rush", "crash", "splash", "smash", "flash",
]
# Same set of real verbs for -ing layer-DLA, with coordinated progressive context
prompts_ing_real = [f"He is walking and {v}" for v in prompts_ed_bare]

# Nonce stems for Phase 2-4 (identical to the existing -ed pipeline)
nonce_stems = [
    "blick", "flimp", "snarp", "twick", "plarg",
    "breld", "sprill", "frunt", "dwing", "blort",
    "trusk", "glamp", "sneld", "plirk", "frumb",
    "brask", "spong", "twang", "clomb", "fleng",
    "crulb", "splaft", "prind", "trave", "skorp",
    "glint", "drunt", "splick", "gramp", "blund",
]
nonce_ed  = [f"Yesterday he walked and {s}" for s in nonce_stems]
nonce_ing = [f"He is walking and {s}"       for s in nonce_stems]

# Corrupt prompts for activation patching: shift the nonce index by 15
shift = lambda i: (i + 15) % len(nonce_stems)
corrupt_ed  = [f"Yesterday he walked and {nonce_stems[shift(i)]}" for i in range(len(nonce_stems))]
corrupt_ing = [f"He is walking and {nonce_stems[shift(i)]}"       for i in range(len(nonce_stems))]

# ── Sanity check ───────────────────────────────────────────
print("\n=== Sanity check: -ing rank on the first 5 nonce prompts ===")
for p in nonce_ing[:5]:
    logits = model(p)[:, -1, :]
    rank = (logits[0].argsort(descending=True) == ing_tok).nonzero().item()
    print(f"  '{p}' -> rank({ing_tok})={rank}")

# ── Helpers (identical to ness pipeline) ────────────────────
def compute_head_dla(prompts, target_tok):
    """Per-prompt head DLA, return (n_prompts, n_layers, n_heads)."""
    all_dlas = []
    target_dir = model.W_U[:, target_tok]
    for prompt in prompts:
        _, cache = model.run_with_cache(prompt)
        head_dlas = torch.zeros(n_layers, n_heads, device=device)
        for layer in range(n_layers):
            z = cache[f"blocks.{layer}.attn.hook_z"][0, -1, :, :]
            W_O = model.W_O[layer]
            head_out = torch.einsum("hd,hdm->hm", z, W_O)
            head_dlas[layer] = (head_out.float() @ target_dir.float())
        all_dlas.append(head_dlas.detach().cpu().numpy())
    return np.array(all_dlas)

def compute_layer_dla(prompts, target_tok):
    target_dir = model.W_U[:, target_tok]
    attn_l_all, mlp_l_all = [], []
    for prompt in prompts:
        _, cache = model.run_with_cache(prompt)
        attn_l, mlp_l = np.zeros(n_layers), np.zeros(n_layers)
        for layer in range(n_layers):
            attn_out = cache[f"blocks.{layer}.hook_attn_out"][0, -1, :]
            attn_l[layer] = (attn_out.float() @ target_dir.float()).item()
            mlp_out = cache[f"blocks.{layer}.hook_mlp_out"][0, -1, :]
            mlp_l[layer] = (mlp_out.float() @ target_dir.float()).item()
        attn_l_all.append(attn_l)
        mlp_l_all.append(mlp_l)
    return {
        "attn": np.mean(attn_l_all, axis=0),
        "mlp":  np.mean(mlp_l_all, axis=0),
    }

def compute_layer_patching(clean_prompts, corrupt_prompts, target_tok):
    recovery = np.zeros(n_layers)
    n = min(len(clean_prompts), len(corrupt_prompts))
    for i in range(n):
        clean_logits, clean_cache = model.run_with_cache(clean_prompts[i])
        clean_logit = clean_logits[0, -1, target_tok].item()
        corrupt_logit = model(corrupt_prompts[i])[0, -1, target_tok].item()
        lr = np.zeros(n_layers)
        for layer in range(n_layers):
            clean_attn = clean_cache[f"blocks.{layer}.hook_attn_out"]
            def patch_hook(value, hook, cv=clean_attn):
                value[:, -1, :] = cv[:, -1, :]
                return value
            patched = model.run_with_hooks(
                corrupt_prompts[i],
                fwd_hooks=[(f"blocks.{layer}.hook_attn_out", patch_hook)],
            )
            patched_logit = patched[0, -1, target_tok].item()
            gap = clean_logit - corrupt_logit
            if abs(gap) > 0.01:
                lr[layer] = (patched_logit - corrupt_logit) / gap
        recovery += lr
    return recovery / n

def get_mean_logit(prompts, token_id):
    return float(np.mean([model(p)[0, -1, token_id].item() for p in prompts]))

def ablate_heads_and_measure(prompts, token_id, heads, mode="zero", mean_cache=None):
    """mode: 'zero' or 'mean'. mean_cache: pre-computed mean z per (layer,head,d_head)."""
    layer_heads = {}
    for (l, h) in heads:
        layer_heads.setdefault(int(l), []).append(int(h))
    def make_hook(layer, hs):
        if mode == "zero":
            def fn(v, hook):
                for h in hs:
                    v[:, :, h, :] = 0.0
                return v
        else:  # mean
            def fn(v, hook):
                for h in hs:
                    v[:, :, h, :] = mean_cache[layer, h].to(v.dtype).to(v.device)
                return v
        return fn
    vals = []
    for p in prompts:
        hooks = [(f"blocks.{l}.attn.hook_z", make_hook(l, hs)) for l, hs in layer_heads.items()]
        logits = model.run_with_hooks(p, fwd_hooks=hooks)[:, -1, :]
        vals.append(logits[0, token_id].item())
    return float(np.mean(vals))

def compute_mean_z(prompts):
    """Mean attention-output `z` per (layer, head, d_head) across the last position
    of every prompt — used for mean ablation."""
    sums = torch.zeros(n_layers, n_heads, model.cfg.d_head, device=device)
    count = 0
    for p in prompts:
        _, cache = model.run_with_cache(p)
        for layer in range(n_layers):
            sums[layer] += cache[f"blocks.{layer}.attn.hook_z"][0, -1, :, :].float()
        count += 1
    return (sums / count).detach()

def bootstrap_corr(x, y, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    r_orig, p_orig = pearsonr(x, y)
    rs = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        r, _ = pearsonr(x[idx], y[idx])
        rs.append(r)
    rs = np.sort(rs)
    return float(r_orig), float(p_orig), float(rs[int(0.025*n_boot)]), float(rs[int(0.975*n_boot)])

# ══════════════════════════════════════════════════════════════
# PHASE 1: Layer-level DLA  (-ed vs -ing, real verbs)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 1: Layer-level DLA  (-ed bare vs -ing coord, real verbs)")
print("=" * 60)
layer_ed  = compute_layer_dla(prompts_ed_bare, ed_tok)
print("  -ed done")
layer_ing = compute_layer_dla(prompts_ing_real, ing_tok)
print("  -ing done")

ac, ap, ac_lo, ac_hi = bootstrap_corr(layer_ed["attn"], layer_ing["attn"])
mc, mp, mc_lo, mc_hi = bootstrap_corr(layer_ed["mlp"],  layer_ing["mlp"])
print(f"  Attn corr: {ac:.3f} (p={ap:.4f})  [95% CI: {ac_lo:.3f}, {ac_hi:.3f}]")
print(f"  MLP  corr: {mc:.3f} (p={mp:.4f})  [95% CI: {mc_lo:.3f}, {mc_hi:.3f}]")

# ── Plot layer DLA ─────────────────────────────────────────
xs = np.arange(n_layers)
fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(xs-0.2, layer_ed["attn"],  width=0.4, label="-ed",  color="#1f77b4")
ax.bar(xs+0.2, layer_ing["attn"], width=0.4, label="-ing", color="#9467bd")
ax.set_xlabel("Layer"); ax.set_ylabel("Attn DLA"); ax.legend()
ax.set_title(f"Layer Attn DLA: -ed vs -ing  (r={ac:.3f})")
plt.tight_layout(); plt.savefig(FIGURES_DIR / "layer_dla_ing_attn.png", dpi=150)
plt.savefig(FIGURES_DIR / "layer_dla_ing_attn.pdf"); plt.close()

fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(xs-0.2, layer_ed["mlp"],  width=0.4, label="-ed",  color="#1f77b4")
ax.bar(xs+0.2, layer_ing["mlp"], width=0.4, label="-ing", color="#9467bd")
ax.set_xlabel("Layer"); ax.set_ylabel("MLP DLA"); ax.legend()
ax.set_title(f"Layer MLP DLA: -ed vs -ing  (r={mc:.3f})")
plt.tight_layout(); plt.savefig(FIGURES_DIR / "layer_dla_ing_mlp.png", dpi=150)
plt.savefig(FIGURES_DIR / "layer_dla_ing_mlp.pdf"); plt.close()

# ══════════════════════════════════════════════════════════════
# PHASE 2: Activation Patching (-ed vs -ing, nonce)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 2: Activation Patching (-ed vs -ing, nonce)")
print("=" * 60)
patch_ed  = compute_layer_patching(nonce_ed,  corrupt_ed,  ed_tok)
print("  -ed done")
patch_ing = compute_layer_patching(nonce_ing, corrupt_ing, ing_tok)
print("  -ing done")

pc, pp, pc_lo, pc_hi = bootstrap_corr(patch_ed, patch_ing)
print(f"  Patching corr: {pc:.3f} (p={pp:.4f})  [95% CI: {pc_lo:.3f}, {pc_hi:.3f}]")

fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(xs, patch_ed,  "-o", label="-ed",  color="#1f77b4")
ax.plot(xs, patch_ing, "-o", label="-ing", color="#9467bd")
ax.set_xlabel("Layer"); ax.set_ylabel("Recovery"); ax.legend()
ax.set_title(f"Patching recovery: -ed vs -ing  (r={pc:.3f})")
plt.tight_layout(); plt.savefig(FIGURES_DIR / "patching_recovery_ing.png", dpi=150)
plt.savefig(FIGURES_DIR / "patching_recovery_ing.pdf"); plt.close()

# ══════════════════════════════════════════════════════════════
# PHASE 3: Headwise DLA (-ed vs -ing, nonce)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 3: Headwise DLA (-ed vs -ing, nonce)")
print("=" * 60)
all_head_ed  = compute_head_dla(nonce_ed,  ed_tok)
print("  -ed per-prompt done")
all_head_ing = compute_head_dla(nonce_ing, ing_tok)
print("  -ing per-prompt done")
head_ed_mean  = all_head_ed.mean(axis=0)
head_ing_mean = all_head_ing.mean(axis=0)

gc, gp, gc_lo, gc_hi = bootstrap_corr(head_ed_mean.flatten(), head_ing_mean.flatten())
top50_ed  = set(np.argsort(head_ed_mean.flatten())[-50:])
top50_ing = set(np.argsort(head_ing_mean.flatten())[-50:])
top50_jac = len(top50_ed & top50_ing) / len(top50_ed | top50_ing)
print(f"  Global head corr: {gc:.3f} (p={gp:.4f})  [95% CI: {gc_lo:.3f}, {gc_hi:.3f}]")
print(f"  Top-50 Jaccard: {top50_jac:.3f}")

# Per-stem correlation
stem_corrs = []
for i in range(len(nonce_stems)):
    r, _ = pearsonr(all_head_ed[i].flatten(), all_head_ing[i].flatten())
    stem_corrs.append(r)
psc = float(np.mean(stem_corrs))
pse = float(np.std(stem_corrs) / np.sqrt(len(stem_corrs)))
print(f"  Per-stem corr: {psc:.3f} +/- {pse:.3f}")

# Plot heatmaps
def plot_heatmap(arr, title, fname):
    fig, ax = plt.subplots(figsize=(4, 7))
    vmax = max(abs(arr.min()), abs(arr.max()))
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xlabel("Head"); ax.set_ylabel("Layer"); ax.set_title(title)
    plt.colorbar(im, ax=ax)
    plt.tight_layout(); plt.savefig(FIGURES_DIR / f"{fname}.png", dpi=150)
    plt.savefig(FIGURES_DIR / f"{fname}.pdf"); plt.close()

plot_heatmap(head_ed_mean,  f"Headwise DLA -> -ed (nonce, ing-pipeline)",  "headwise_dla_ing_ed")
plot_heatmap(head_ing_mean, f"Headwise DLA -> -ing (nonce)",                "headwise_dla_ing_ing")

# ══════════════════════════════════════════════════════════════
# PHASE 4: Selective Head Ablation (-ed vs -ing)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 4: Selective Ablation (-ed vs -ing, nonce)")
print("=" * 60)
n_s = 10
ed_sel  = head_ed_mean  - head_ing_mean
ing_sel = head_ing_mean - head_ed_mean
ed_idx  = list(zip(*np.unravel_index(np.argsort(ed_sel.flatten())[-n_s:],  (n_layers, n_heads))))
ing_idx = list(zip(*np.unravel_index(np.argsort(ing_sel.flatten())[-n_s:], (n_layers, n_heads))))
ed_idx  = [(int(l), int(h)) for l, h in ed_idx]
ing_idx = [(int(l), int(h)) for l, h in ing_idx]
print(f"  ed-selective heads (vs -ing): {sorted(ed_idx)}")
print(f"  ing-selective heads:          {sorted(ing_idx)}")

b_ed  = get_mean_logit(nonce_ed,  ed_tok)
b_ing = get_mean_logit(nonce_ing, ing_tok)
print(f"  Baselines: ed={b_ed:.3f}, ing={b_ing:.3f}")

# zero ablation
a_ed_ed   = ablate_heads_and_measure(nonce_ed,  ed_tok,  ed_idx)
a_ed_ing  = ablate_heads_and_measure(nonce_ing, ing_tok, ed_idx)
a_ing_ed  = ablate_heads_and_measure(nonce_ed,  ed_tok,  ing_idx)
a_ing_ing = ablate_heads_and_measure(nonce_ing, ing_tok, ing_idx)
drop_zero = {
    "ablate_ed":  {"drop_ed":  float(b_ed  - a_ed_ed),  "drop_ing": float(b_ing - a_ed_ing)},
    "ablate_ing": {"drop_ed":  float(b_ed  - a_ing_ed), "drop_ing": float(b_ing - a_ing_ing)},
}
print(f"  Ablate ed-heads:  drop_ed={drop_zero['ablate_ed']['drop_ed']:.3f},  drop_ing={drop_zero['ablate_ed']['drop_ing']:.3f}")
print(f"  Ablate ing-heads: drop_ed={drop_zero['ablate_ing']['drop_ed']:.3f},  drop_ing={drop_zero['ablate_ing']['drop_ing']:.3f}")

# mean ablation control
print("  Computing mean-z over all nonce prompts (for mean ablation control)...")
mean_z = compute_mean_z(nonce_ed + nonce_ing)
m_ed_ed   = ablate_heads_and_measure(nonce_ed,  ed_tok,  ed_idx,  mode="mean", mean_cache=mean_z)
m_ed_ing  = ablate_heads_and_measure(nonce_ing, ing_tok, ed_idx,  mode="mean", mean_cache=mean_z)
m_ing_ed  = ablate_heads_and_measure(nonce_ed,  ed_tok,  ing_idx, mode="mean", mean_cache=mean_z)
m_ing_ing = ablate_heads_and_measure(nonce_ing, ing_tok, ing_idx, mode="mean", mean_cache=mean_z)
drop_mean = {
    "ablate_ed":  {"drop_ed":  float(b_ed  - m_ed_ed),  "drop_ing": float(b_ing - m_ed_ing)},
    "ablate_ing": {"drop_ed":  float(b_ed  - m_ing_ed), "drop_ing": float(b_ing - m_ing_ing)},
}
print(f"  [mean] ablate ed-heads:  drop_ed={drop_mean['ablate_ed']['drop_ed']:.3f},  drop_ing={drop_mean['ablate_ed']['drop_ing']:.3f}")
print(f"  [mean] ablate ing-heads: drop_ed={drop_mean['ablate_ing']['drop_ed']:.3f},  drop_ing={drop_mean['ablate_ing']['drop_ing']:.3f}")

# random baseline
print("  Running 10 random-head ablation rounds...")
rng = np.random.RandomState(42)
rand_drops_ed, rand_drops_ing = [], []
for _ in range(10):
    flat_idx = rng.choice(n_layers * n_heads, n_s, replace=False)
    rh = [(int(i // n_heads), int(i % n_heads)) for i in flat_idx]
    a1 = ablate_heads_and_measure(nonce_ed,  ed_tok,  rh)
    a2 = ablate_heads_and_measure(nonce_ing, ing_tok, rh)
    rand_drops_ed.append(b_ed - a1)
    rand_drops_ing.append(b_ing - a2)
drop_random = {
    "drop_ed":  {"mean": float(np.mean(rand_drops_ed)),  "std": float(np.std(rand_drops_ed))},
    "drop_ing": {"mean": float(np.mean(rand_drops_ing)), "std": float(np.std(rand_drops_ing))},
}
print(f"  Random baseline: drop_ed={drop_random['drop_ed']['mean']:.3f}+/-{drop_random['drop_ed']['std']:.3f},  drop_ing={drop_random['drop_ing']['mean']:.3f}+/-{drop_random['drop_ing']['std']:.3f}")

# Bar chart
labels = ["Ablate ed-sel\n-> ed", "Ablate ed-sel\n-> ing",
          "Ablate ing-sel\n-> ed", "Ablate ing-sel\n-> ing"]
vals = [drop_zero["ablate_ed"]["drop_ed"],
        drop_zero["ablate_ed"]["drop_ing"],
        drop_zero["ablate_ing"]["drop_ed"],
        drop_zero["ablate_ing"]["drop_ing"]]
colors = ["#1f77b4", "#9467bd", "#1f77b4", "#9467bd"]
fig, ax = plt.subplots(figsize=(6, 3.2))
bars = ax.bar(range(4), vals, color=colors)
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Logit drop (positive = disruption)")
ax.axhline(0, color="black", lw=0.7)
ax.set_title("Selective-head ablation: -ed vs -ing")
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + (0.1 if v >= 0 else -0.2),
            f"{v:+.2f}", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(FIGURES_DIR / "ablation_impact_ing.png", dpi=150)
plt.savefig(FIGURES_DIR / "ablation_impact_ing.pdf"); plt.close()

# ── EARLY SAVE: stash all main results before the cross-pair section
#                so even if cross-pair fails we keep them.
early = {
    "phase1": {
        "attn_ed":  layer_ed["attn"].tolist(),
        "attn_ing": layer_ing["attn"].tolist(),
        "mlp_ed":   layer_ed["mlp"].tolist(),
        "mlp_ing":  layer_ing["mlp"].tolist(),
        "attn_corr": ac, "attn_p": ap, "attn_ci": [ac_lo, ac_hi],
        "mlp_corr":  mc, "mlp_p":  mp, "mlp_ci":  [mc_lo, mc_hi],
    },
    "phase2": {
        "recovery_ed":  patch_ed.tolist(),
        "recovery_ing": patch_ing.tolist(),
        "corr": pc, "p": pp, "ci": [pc_lo, pc_hi],
    },
    "phase3": {
        "head_ed":  head_ed_mean.tolist(),
        "head_ing": head_ing_mean.tolist(),
        "global_corr": gc, "global_p": gp, "global_ci": [gc_lo, gc_hi],
        "top50_jaccard": top50_jac,
        "per_stem_mean": psc, "per_stem_se": pse,
    },
    "phase4": {
        "ed_heads":  ed_idx,
        "ing_heads": ing_idx,
        "baseline_ed":  b_ed,
        "baseline_ing": b_ing,
        "ablation_zero": drop_zero,
        "ablation_mean": drop_mean,
        "random_baseline": drop_random,
    },
}
with open(RESULTS_DIR / "ing_results_partial.json", "w") as f:
    json.dump(early, f, indent=2)
print(f"\n[checkpoint] Saved {RESULTS_DIR / 'ing_results_partial.json'}")

# ══════════════════════════════════════════════════════════════
# CROSS-PAIR COMPARISON with -ly and -ness from stored results
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("CROSS-PAIR: ed-selective head stability across pairs (ly, ness, ing)")
print("=" * 60)

with open(RESULTS_DIR / "final_results.json") as f:
    final = json.load(f)
with open(RESULTS_DIR / "ness_results.json") as f:
    ness_raw = json.load(f)
# Unwrap ness structure: keys live under "ness_pair"
ness = ness_raw["ness_pair"] if "ness_pair" in ness_raw else ness_raw
ness_cross = ness_raw.get("cross_pair", {})

ed_set_ly   = set(tuple(x) for x in final["phase4"]["ed_heads"])
ed_set_ness = set(tuple(x) for x in ness["phase4"]["ed_heads"])
ed_set_ing  = set(ed_idx)

def jacc(a, b):
    return (len(a & b) / len(a | b)) if (a | b) else 0.0

print(f"  ed-sel vs -ly  : {sorted(ed_set_ly)}")
print(f"  ed-sel vs -ness: {sorted(ed_set_ness)}")
print(f"  ed-sel vs -ing : {sorted(ed_set_ing)}")
print(f"  Overlap ed(ly) ∩ ed(ness) = {len(ed_set_ly & ed_set_ness)}/10, Jaccard={jacc(ed_set_ly, ed_set_ness):.3f}")
print(f"  Overlap ed(ly) ∩ ed(ing)  = {len(ed_set_ly & ed_set_ing)}/10, Jaccard={jacc(ed_set_ly, ed_set_ing):.3f}")
print(f"  Overlap ed(ness)∩ ed(ing) = {len(ed_set_ness & ed_set_ing)}/10, Jaccard={jacc(ed_set_ness, ed_set_ing):.3f}")

# Cross-derivation: ly-sel vs ness-sel vs ing-sel
ly_set   = set(tuple(x) for x in final["phase4"]["ly_heads"])
# In ness pipeline the derivation-selective set might be stored as 'ness_heads' or 'deriv_heads'
ness_set_key = "ness_heads" if "ness_heads" in ness["phase4"] else ("deriv_heads" if "deriv_heads" in ness["phase4"] else None)
if ness_set_key is None:
    # fall back to cross_pair section
    ness_set = set(tuple(x) for x in ness_cross.get("ness_selective_heads", []))
else:
    ness_set = set(tuple(x) for x in ness["phase4"][ness_set_key])
ing_set  = set(ing_idx)
print(f"\n  Cross-suffix selective sets:")
print(f"   ly-sel ∩ ness-sel = {len(ly_set & ness_set)}/10, Jaccard={jacc(ly_set, ness_set):.3f}")
print(f"   ly-sel ∩ ing-sel  = {len(ly_set & ing_set)}/10,  Jaccard={jacc(ly_set, ing_set):.3f}")
print(f"   ness-sel ∩ ing-sel= {len(ness_set & ing_set)}/10, Jaccard={jacc(ness_set, ing_set):.3f}")

# Critical comparison: within-inflection (ed-sel vs ing-sel = SAME pair)
# would not be meaningful; instead compare the head-level r and Jaccard
# of ed/ing against ed/ly and ed/ness
print(f"\n  *** WITHIN-INFLECTION vs CROSS-TYPE head-level overlap ***")
print(f"  ed/ing (within-infl):  r={gc:.3f}, Jaccard(top-50)={top50_jac:.3f}, per-stem r={psc:+.3f}")
print(f"  ed/ly  (cross-type):   r={final['phase3']['global_corr']:.3f}, Jaccard={final['phase3']['top50_jaccard']:.3f}, per-stem r={final['phase3']['per_stem_mean']:+.3f}")
print(f"  ed/ness(cross-type):   r={ness['phase3']['global_corr']:.3f}, Jaccard={ness['phase3']['top50_jaccard']:.3f}, per-stem r={ness['phase3']['per_stem_mean']:+.3f}")

# ══════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════
results = {
    "phase1": {
        "attn_ed":  layer_ed["attn"].tolist(),
        "attn_ing": layer_ing["attn"].tolist(),
        "mlp_ed":   layer_ed["mlp"].tolist(),
        "mlp_ing":  layer_ing["mlp"].tolist(),
        "attn_corr": ac, "attn_p": ap, "attn_ci": [ac_lo, ac_hi],
        "mlp_corr":  mc, "mlp_p":  mp, "mlp_ci":  [mc_lo, mc_hi],
    },
    "phase2": {
        "recovery_ed":  patch_ed.tolist(),
        "recovery_ing": patch_ing.tolist(),
        "corr": pc, "p": pp, "ci": [pc_lo, pc_hi],
    },
    "phase3": {
        "head_ed":  head_ed_mean.tolist(),
        "head_ing": head_ing_mean.tolist(),
        "global_corr": gc, "global_p": gp, "global_ci": [gc_lo, gc_hi],
        "top50_jaccard": top50_jac,
        "per_stem_mean": psc, "per_stem_se": pse,
    },
    "phase4": {
        "ed_heads":  ed_idx,
        "ing_heads": ing_idx,
        "baseline_ed":  b_ed,
        "baseline_ing": b_ing,
        "ablation_zero": drop_zero,
        "ablation_mean": drop_mean,
        "random_baseline": drop_random,
    },
    "cross_pair": {
        "ed_set_ly":   sorted(list(ed_set_ly)),
        "ed_set_ness": sorted(list(ed_set_ness)),
        "ed_set_ing":  sorted(list(ed_set_ing)),
        "jaccard_ed_ly_ness": jacc(ed_set_ly, ed_set_ness),
        "jaccard_ed_ly_ing":  jacc(ed_set_ly, ed_set_ing),
        "jaccard_ed_ness_ing":jacc(ed_set_ness, ed_set_ing),
        "jaccard_ly_ness":  jacc(ly_set, ness_set),
        "jaccard_ly_ing":   jacc(ly_set, ing_set),
        "jaccard_ness_ing": jacc(ness_set, ing_set),
    },
    "templates": {
        "phase1_ed":  "{v}    (bare)",
        "phase1_ing": "He is walking and {v}",
        "phase24_ed":  "Yesterday he walked and {nonce}",
        "phase24_ing": "He is walking and {nonce}",
    },
}
with open(RESULTS_DIR / "ing_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved: {RESULTS_DIR / 'ing_results.json'}")
print("Done.")
