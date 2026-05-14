"""
Pipeline for -ed vs -ness comparison + confidence intervals for both pairs.
Runs all 4 phases (Layer DLA, Patching, Headwise DLA, Ablation) for -ed/-ness,
then computes bootstrap CIs for both -ed/-ly and -ed/-ness results,
and cross-pair comparison (ly-selective vs ness-selective heads).
"""
import torch
import json
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR = Path(__file__).parent.parent / "figures"

# ── Load model ──────────────────────────────────────────────
print("Loading Gemma-2-2b with TransformerLens...")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gemma-2-2b", dtype=torch.float16)
device = model.cfg.device
n_layers = model.cfg.n_layers
n_heads = model.cfg.n_heads

ed_tok = 509    # "ed"
ly_tok = 605    # "ly"
ness_tok = 1746 # "ness"

# ── Prompts for -ness ──────────────────────────────────────
# Real-word adjective stems where stem+ness = 2 tokens and -ness is predicted
prompts_ness = [
    "sad", "soft", "bold", "calm", "cold",
    "fair", "fond", "glad", "hard", "keen",
    "loud", "mild", "neat", "rich", "weak",
    "wild", "warm", "sharp", "rough", "tough",
]

# Real-word verb stems for -ed (same as original pipeline)
prompts_ed = [
    "walk", "climb", "talk", "jump", "laugh",
    "push", "pull", "shout", "scream", "cook",
    "clean", "paint", "sketch", "twist", "march",
    "rush", "crash", "splash", "smash", "flash",
]

# Nonce stems for -ed (coordinated VP, same as original)
nonce_stems_ed = [
    "blick", "flimp", "snarp", "twick", "plarg",
    "breld", "sprill", "frunt", "dwing", "blort",
    "trusk", "glamp", "sneld", "plirk", "frumb",
    "brask", "spong", "twang", "clomb", "fleng",
    "crulb", "splaft", "prind", "trave", "skorp",
    "glint", "drunt", "splick", "gramp", "blund",
]
nonce_ed = [f"Yesterday he walked and {s}" for s in nonce_stems_ed]

# For -ness: coordinated NP pattern (like "sadness and [stem]")
# Uses real adjective stems (30 total)
adj_stems_ness = [
    "sad", "soft", "bold", "calm", "cold",
    "fair", "fond", "glad", "hard", "keen",
    "loud", "mild", "neat", "rich", "weak",
    "wild", "warm", "sharp", "rough", "tough",
    "sweet", "slim", "stiff", "swift", "vast",
    "mad", "just", "frank", "eager", "proud",
]
# Template: "sadness and [stem]" -> forces -ness continuation
nonce_ness = [f"sadness and {s}" for s in adj_stems_ness]

# Also keep -ly prompts for cross-pair comparison
adj_stems_ly = [
    "firm", "strict", "fair", "calm", "proud",
    "deep", "poor", "rough", "brief", "bold",
    "glad", "keen", "fond", "grim", "plain",
    "mild", "vast", "rare", "mere", "pure",
    "wise", "harsh", "swift", "clear", "sharp",
    "steep", "dull", "blunt", "crude", "dense",
]
nonce_ly = adj_stems_ly

print(f"Prompts: {len(prompts_ed)} ed, {len(prompts_ness)} ness")
print(f"Nonce/stems: {len(nonce_ed)} ed, {len(nonce_ness)} ness, {len(nonce_ly)} ly")

# ── Validation ──────────────────────────────────────────────
print("\n=== Validation ===")
for p in nonce_ness[:5]:
    logits = model(p)[:, -1, :]
    rank = (logits[0].argsort(descending=True) == ness_tok).nonzero().item()
    print(f"  ness: '{p}' -> rank {rank}")
for p in nonce_ed[:5]:
    logits = model(p)[:, -1, :]
    rank = (logits[0].argsort(descending=True) == ed_tok).nonzero().item()
    print(f"  ed:   '{p}' -> rank {rank}")

# ── Helper functions ────────────────────────────────────────
def compute_head_dla(prompts, target_tok):
    """Compute per-head DLA toward target token, return (n_layers, n_heads) array."""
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
    return np.array(all_dlas)  # (n_prompts, n_layers, n_heads)

def compute_head_dla_mean(prompts, target_tok):
    """Return mean DLA across prompts."""
    return compute_head_dla(prompts, target_tok).mean(axis=0)

def compute_layer_dla(prompts, target_tok):
    """Compute per-layer DLA (attention + MLP) toward target token."""
    target_dir = model.W_U[:, target_tok]
    attn_dlas, mlp_dlas = [], []
    for prompt in prompts:
        _, cache = model.run_with_cache(prompt)
        attn_l, mlp_l = np.zeros(n_layers), np.zeros(n_layers)
        for layer in range(n_layers):
            attn_out = cache[f"blocks.{layer}.hook_attn_out"][0, -1, :]
            attn_l[layer] = (attn_out.float() @ target_dir.float()).item()
            mlp_out = cache[f"blocks.{layer}.hook_mlp_out"][0, -1, :]
            mlp_l[layer] = (mlp_out.float() @ target_dir.float()).item()
        attn_dlas.append(attn_l)
        mlp_dlas.append(mlp_l)
    return {"attn": np.mean(attn_dlas, axis=0), "mlp": np.mean(mlp_dlas, axis=0)}

def compute_layer_patching(clean_prompts, corrupt_prompts, target_tok):
    """Layer-level activation patching: measure recovery when patching each layer."""
    recovery = np.zeros(n_layers)
    n = min(len(clean_prompts), len(corrupt_prompts))
    for i in range(n):
        clean_logits, clean_cache = model.run_with_cache(clean_prompts[i])
        clean_logit = clean_logits[0, -1, target_tok].item()
        corrupt_logits = model(corrupt_prompts[i])
        corrupt_logit = corrupt_logits[0, -1, target_tok].item()
        lr = np.zeros(n_layers)
        for layer in range(n_layers):
            clean_attn = clean_cache[f"blocks.{layer}.hook_attn_out"]
            def patch_hook(value, hook, cv=clean_attn):
                value[:, -1, :] = cv[:, -1, :]
                return value
            patched = model.run_with_hooks(corrupt_prompts[i],
                fwd_hooks=[(f"blocks.{layer}.hook_attn_out", patch_hook)])
            patched_logit = patched[0, -1, target_tok].item()
            gap = clean_logit - corrupt_logit
            if abs(gap) > 0.01:
                lr[layer] = (patched_logit - corrupt_logit) / gap
        recovery += lr
    return recovery / n

def get_mean_logit(prompts, token_id):
    """Get mean logit for target token across prompts."""
    return np.mean([model(p)[0, -1, token_id].item() for p in prompts])

def ablate_heads_and_measure(prompts, token_id, heads):
    """Zero-ablate a set of heads and measure mean logit for target token."""
    layer_heads = {}
    for (l, h) in heads:
        layer_heads.setdefault(l, []).append(h)
    def make_hook(hs):
        def fn(v, hook):
            for h in hs:
                v[:, :, h, :] = 0.0
            return v
        return fn
    vals = []
    for p in prompts:
        hooks = [(f"blocks.{l}.attn.hook_z", make_hook(hs)) for l, hs in layer_heads.items()]
        logits = model.run_with_hooks(p, fwd_hooks=hooks)[:, -1, :]
        vals.append(logits[0, token_id].item())
    return np.mean(vals)

def bootstrap_corr(x, y, n_boot=1000, seed=42):
    """Bootstrap confidence interval for Pearson correlation."""
    rng = np.random.RandomState(seed)
    r_orig, p_orig = pearsonr(x, y)
    rs = []
    n = len(x)
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        r, _ = pearsonr(x[idx], y[idx])
        rs.append(r)
    rs = np.sort(rs)
    ci_lo = rs[int(0.025 * n_boot)]
    ci_hi = rs[int(0.975 * n_boot)]
    return r_orig, p_orig, ci_lo, ci_hi

# ══════════════════════════════════════════════════════════════
# PHASE 1: Layer-level DLA for -ed vs -ness
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 1: Layer-level DLA (-ed vs -ness)")
print("=" * 60)
layer_ed = compute_layer_dla(prompts_ed, ed_tok)
print("  -ed done")
layer_ness = compute_layer_dla(prompts_ness, ness_tok)
print("  -ness done")

ac_n, ap_n, ac_lo, ac_hi = bootstrap_corr(layer_ed["attn"], layer_ness["attn"])
mc_n, mp_n, mc_lo, mc_hi = bootstrap_corr(layer_ed["mlp"], layer_ness["mlp"])
print(f"  Attn corr: {ac_n:.3f} (p={ap_n:.4f}) [95% CI: {ac_lo:.3f}, {ac_hi:.3f}]")
print(f"  MLP corr:  {mc_n:.3f} (p={mp_n:.4f}) [95% CI: {mc_lo:.3f}, {mc_hi:.3f}]")

# ══════════════════════════════════════════════════════════════
# PHASE 2: Activation Patching for -ed vs -ness
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 2: Activation Patching (-ed vs -ness)")
print("=" * 60)
corrupt_ed = [f"Yesterday he walked and {nonce_stems_ed[(i+15)%30]}" for i in range(30)]
corrupt_ness = [f"sadness and {adj_stems_ness[(i+15)%30]}" for i in range(30)]

patch_ed_n = compute_layer_patching(nonce_ed, corrupt_ed, ed_tok)
print("  -ed done")
patch_ness = compute_layer_patching(nonce_ness, corrupt_ness, ness_tok)
print("  -ness done")

pc_n, pp_n, pc_lo, pc_hi = bootstrap_corr(patch_ed_n, patch_ness)
print(f"  Patching corr: {pc_n:.3f} (p={pp_n:.4f}) [95% CI: {pc_lo:.3f}, {pc_hi:.3f}]")

# ══════════════════════════════════════════════════════════════
# PHASE 3: Headwise DLA for -ed vs -ness
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 3: Headwise DLA (-ed vs -ness)")
print("=" * 60)

# Get per-prompt DLAs for bootstrap
all_head_ed = compute_head_dla(nonce_ed, ed_tok)       # (30, 26, 8)
print("  -ed done (per-prompt)")
all_head_ness = compute_head_dla(nonce_ness, ness_tok)  # (30, 26, 8)
print("  -ness done (per-prompt)")

head_ed_mean = all_head_ed.mean(axis=0)
head_ness_mean = all_head_ness.mean(axis=0)

gc_n, gp_n, gc_lo, gc_hi = bootstrap_corr(head_ed_mean.flatten(), head_ness_mean.flatten())
top50_ed = set(np.argsort(head_ed_mean.flatten())[-50:])
top50_ness = set(np.argsort(head_ness_mean.flatten())[-50:])
jaccard_n = len(top50_ed & top50_ness) / len(top50_ed | top50_ness)
print(f"  Global corr: {gc_n:.3f} (p={gp_n:.4f}) [95% CI: {gc_lo:.3f}, {gc_hi:.3f}]")
print(f"  Top-50 Jaccard: {jaccard_n:.3f}")

# Per-stem correlation with CI
stem_corrs_n = []
for i in range(30):
    r, _ = pearsonr(all_head_ed[i].flatten(), all_head_ness[i].flatten())
    stem_corrs_n.append(r)
    if (i + 1) % 10 == 0:
        print(f"  Per-stem: {i+1}/30")
msc_n = np.mean(stem_corrs_n)
sec_n = np.std(stem_corrs_n) / np.sqrt(30)
print(f"  Per-stem corr: {msc_n:.3f} +/- {sec_n:.3f}")

# ══════════════════════════════════════════════════════════════
# PHASE 4: Selective Head Ablation for -ed vs -ness
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 4: Selective Ablation (-ed vs -ness)")
print("=" * 60)

ed_sel_n = head_ed_mean - head_ness_mean
ness_sel = head_ness_mean - head_ed_mean
n_s = 10
ed_idx_n = list(zip(*np.unravel_index(np.argsort(ed_sel_n.flatten())[-n_s:], (n_layers, n_heads))))
ness_idx = list(zip(*np.unravel_index(np.argsort(ness_sel.flatten())[-n_s:], (n_layers, n_heads))))
print(f"  ed-selective:   {ed_idx_n}")
print(f"  ness-selective: {ness_idx}")

b_ed_n = get_mean_logit(nonce_ed, ed_tok)
b_ness = get_mean_logit(nonce_ness, ness_tok)
print(f"  Baselines: ed={b_ed_n:.3f}, ness={b_ness:.3f}")

a_ness_ness = ablate_heads_and_measure(nonce_ness, ness_tok, ness_idx)
a_ness_ed = ablate_heads_and_measure(nonce_ed, ed_tok, ness_idx)
a_ed_ed_n = ablate_heads_and_measure(nonce_ed, ed_tok, ed_idx_n)
a_ed_ness = ablate_heads_and_measure(nonce_ness, ness_tok, ed_idx_n)

d_n = {
    "ablate_ness": {"drop_ness": float(b_ness - a_ness_ness), "drop_ed": float(b_ed_n - a_ness_ed)},
    "ablate_ed": {"drop_ed": float(b_ed_n - a_ed_ed_n), "drop_ness": float(b_ness - a_ed_ness)},
}
print(f"  Ablate ness-heads: drop_ness={d_n['ablate_ness']['drop_ness']:.3f}, drop_ed={d_n['ablate_ness']['drop_ed']:.3f}")
print(f"  Ablate ed-heads:   drop_ed={d_n['ablate_ed']['drop_ed']:.3f}, drop_ness={d_n['ablate_ed']['drop_ness']:.3f}")

# ══════════════════════════════════════════════════════════════
# CROSS-PAIR COMPARISON: ly-selective vs ness-selective heads
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("CROSS-PAIR: ly-selective vs ness-selective head overlap")
print("=" * 60)

# Load original -ly results
with open(RESULTS_DIR / "final_results.json") as f:
    orig = json.load(f)

head_ly_mean = np.array(orig["phase3"]["head_ly"])
ly_sel_orig = head_ly_mean - np.array(orig["phase3"]["head_ed"])
ly_idx_orig = list(zip(*np.unravel_index(np.argsort(ly_sel_orig.flatten())[-n_s:], (n_layers, n_heads))))

ly_set = set(tuple(x) for x in ly_idx_orig)
ness_set = set(tuple(x) for x in ness_idx)
cross_overlap = len(ly_set & ness_set)
cross_jaccard = len(ly_set & ness_set) / len(ly_set | ness_set) if len(ly_set | ness_set) > 0 else 0
print(f"  ly-selective heads:   {sorted(ly_set)}")
print(f"  ness-selective heads: {sorted(ness_set)}")
print(f"  Overlap: {cross_overlap}/{n_s} heads")
print(f"  Jaccard: {cross_jaccard:.3f}")

# Also compare ed-selective heads between both experiments
ed_idx_orig = [tuple(x) for x in orig["phase4"]["ed_heads"]]
ed_set_orig = set(ed_idx_orig)
ed_set_new = set(tuple(x) for x in ed_idx_n)
ed_stability = len(ed_set_orig & ed_set_new)
ed_jaccard = len(ed_set_orig & ed_set_new) / len(ed_set_orig | ed_set_new) if len(ed_set_orig | ed_set_new) > 0 else 0
print(f"\n  ed-selective (vs ly): {sorted(ed_set_orig)}")
print(f"  ed-selective (vs ness): {sorted(ed_set_new)}")
print(f"  Overlap: {ed_stability}/{n_s} heads")
print(f"  Jaccard: {ed_jaccard:.3f}")

# ══════════════════════════════════════════════════════════════
# CONFIDENCE INTERVALS for original -ed/-ly results (bootstrap)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("CONFIDENCE INTERVALS for -ed/-ly (from stored results)")
print("=" * 60)

# Recompute head DLAs for -ly to get per-prompt data
print("  Computing per-prompt DLAs for -ly...")
all_head_ly = compute_head_dla(nonce_ly, ly_tok)
head_ly_fresh = all_head_ly.mean(axis=0)

# Recompute head DLAs for -ed (already have from ness pipeline)
head_ed_fresh = all_head_ed.mean(axis=0)

gc_ly, gp_ly, gc_ly_lo, gc_ly_hi = bootstrap_corr(head_ed_fresh.flatten(), head_ly_fresh.flatten())
print(f"  Head-level corr (ed/ly): {gc_ly:.3f} [95% CI: {gc_ly_lo:.3f}, {gc_ly_hi:.3f}]")

# Layer-level CIs for original pair
layer_ly = compute_layer_dla(adj_stems_ly[:20], ly_tok)
ac_ly, _, ac_ly_lo, ac_ly_hi = bootstrap_corr(layer_ed["attn"], layer_ly["attn"])
mc_ly, _, mc_ly_lo, mc_ly_hi = bootstrap_corr(layer_ed["mlp"], layer_ly["mlp"])
print(f"  Layer Attn corr (ed/ly): {ac_ly:.3f} [95% CI: {ac_ly_lo:.3f}, {ac_ly_hi:.3f}]")
print(f"  Layer MLP corr (ed/ly):  {mc_ly:.3f} [95% CI: {mc_ly_lo:.3f}, {mc_ly_hi:.3f}]")

# Per-stem CIs for -ed/-ly
stem_corrs_ly = []
for i in range(30):
    r, _ = pearsonr(all_head_ed[i].flatten(), all_head_ly[i].flatten())
    stem_corrs_ly.append(r)
msc_ly = np.mean(stem_corrs_ly)
sec_ly = np.std(stem_corrs_ly) / np.sqrt(30)
print(f"  Per-stem corr (ed/ly): {msc_ly:.3f} +/- {sec_ly:.3f}")

# ══════════════════════════════════════════════════════════════
# SAVE ALL RESULTS
# ══════════════════════════════════════════════════════════════
all_results = {
    "ness_pair": {
        "phase1": {
            "attn_ed": layer_ed["attn"].tolist(), "mlp_ed": layer_ed["mlp"].tolist(),
            "attn_ness": layer_ness["attn"].tolist(), "mlp_ness": layer_ness["mlp"].tolist(),
            "attn_corr": float(ac_n), "attn_p": float(ap_n),
            "attn_ci": [float(ac_lo), float(ac_hi)],
            "mlp_corr": float(mc_n), "mlp_p": float(mp_n),
            "mlp_ci": [float(mc_lo), float(mc_hi)],
        },
        "phase2": {
            "recovery_ed": patch_ed_n.tolist(), "recovery_ness": patch_ness.tolist(),
            "corr": float(pc_n), "p": float(pp_n),
            "ci": [float(pc_lo), float(pc_hi)],
        },
        "phase3": {
            "head_ed": head_ed_mean.tolist(), "head_ness": head_ness_mean.tolist(),
            "global_corr": float(gc_n), "global_p": float(gp_n),
            "global_ci": [float(gc_lo), float(gc_hi)],
            "top50_jaccard": float(jaccard_n),
            "per_stem_mean": float(msc_n), "per_stem_se": float(sec_n),
        },
        "phase4": {
            "ed_heads": [[int(l), int(h)] for l, h in ed_idx_n],
            "ness_heads": [[int(l), int(h)] for l, h in ness_idx],
            "baseline_ed": float(b_ed_n), "baseline_ness": float(b_ness),
            **d_n,
        },
    },
    "cross_pair": {
        "ly_selective_heads": [[int(l), int(h)] for l, h in ly_idx_orig],
        "ness_selective_heads": [[int(l), int(h)] for l, h in ness_idx],
        "ly_ness_overlap": int(cross_overlap),
        "ly_ness_jaccard": float(cross_jaccard),
        "ed_heads_vs_ly": [[int(l), int(h)] for l, h in ed_idx_orig],
        "ed_heads_vs_ness": [[int(l), int(h)] for l, h in ed_idx_n],
        "ed_stability_overlap": int(ed_stability),
        "ed_stability_jaccard": float(ed_jaccard),
    },
    "confidence_intervals": {
        "ed_ly": {
            "layer_attn": {"r": float(ac_ly), "ci": [float(ac_ly_lo), float(ac_ly_hi)]},
            "layer_mlp": {"r": float(mc_ly), "ci": [float(mc_ly_lo), float(mc_ly_hi)]},
            "head_global": {"r": float(gc_ly), "ci": [float(gc_ly_lo), float(gc_ly_hi)]},
            "per_stem": {"mean": float(msc_ly), "se": float(sec_ly)},
        },
        "ed_ness": {
            "layer_attn": {"r": float(ac_n), "ci": [float(ac_lo), float(ac_hi)]},
            "layer_mlp": {"r": float(mc_n), "ci": [float(mc_lo), float(mc_hi)]},
            "head_global": {"r": float(gc_n), "ci": [float(gc_lo), float(gc_hi)]},
            "per_stem": {"mean": float(msc_n), "se": float(sec_n)},
        },
    },
}

with open(RESULTS_DIR / "ness_results.json", "w") as f:
    json.dump(all_results, f, indent=2)
print(f"\nSaved to {RESULTS_DIR / 'ness_results.json'}")

# ══════════════════════════════════════════════════════════════
# GENERATE FIGURES
# ══════════════════════════════════════════════════════════════
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = np.arange(n_layers)

# Figure: Layer DLA for -ed vs -ness
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(x - 0.2, layer_ed["attn"], 0.4, label="-ed", alpha=0.8)
axes[0].bar(x + 0.2, layer_ness["attn"], 0.4, label="-ness", alpha=0.8, color="green")
axes[0].set_xlabel("Layer"); axes[0].set_ylabel("DLA")
axes[0].set_title(f"Attention DLA (r={ac_n:.2f})")
axes[0].legend()
axes[1].bar(x - 0.2, layer_ed["mlp"], 0.4, label="-ed", alpha=0.8)
axes[1].bar(x + 0.2, layer_ness["mlp"], 0.4, label="-ness", alpha=0.8, color="green")
axes[1].set_xlabel("Layer"); axes[1].set_ylabel("DLA")
axes[1].set_title(f"MLP DLA (r={mc_n:.2f})")
axes[1].legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "layer_dla_ness.png", dpi=150)
plt.savefig(FIGURES_DIR / "layer_dla_ness.pdf", dpi=150)
plt.close()

# Split into separate panels for single-column layout
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - 0.2, layer_ed["attn"], 0.4, label="-ed", alpha=0.8)
ax.bar(x + 0.2, layer_ness["attn"], 0.4, label="-ness", alpha=0.8, color="green")
ax.set_xlabel("Layer"); ax.set_ylabel("DLA")
ax.set_title(f"Attention DLA: -ed vs -ness (r={ac_n:.2f})")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "layer_dla_ness_attn.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - 0.2, layer_ed["mlp"], 0.4, label="-ed", alpha=0.8)
ax.bar(x + 0.2, layer_ness["mlp"], 0.4, label="-ness", alpha=0.8, color="green")
ax.set_xlabel("Layer"); ax.set_ylabel("DLA")
ax.set_title(f"MLP DLA: -ed vs -ness (r={mc_n:.2f})")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "layer_dla_ness_mlp.png", dpi=150)
plt.close()

# Figure: Patching for -ed vs -ness
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(range(n_layers), patch_ed_n, 'o-', label="-ed", alpha=0.8)
ax.plot(range(n_layers), patch_ness, 's-', label="-ness", alpha=0.8, color="green")
ax.set_xlabel("Layer"); ax.set_ylabel("Recovery")
ax.set_title(f"Activation Patching: -ed vs -ness (r={pc_n:.2f})")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "patching_recovery_ness.png", dpi=150)
plt.savefig(FIGURES_DIR / "patching_recovery_ness.pdf", dpi=150)
plt.close()

# Figure: Headwise DLA heatmaps for -ness
fig, axes = plt.subplots(1, 2, figsize=(12, 8))
vm = max(np.abs(head_ed_mean).max(), np.abs(head_ness_mean).max())
im0 = axes[0].imshow(head_ed_mean, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm)
axes[0].set_xlabel("Head"); axes[0].set_ylabel("Layer"); axes[0].set_title("DLA toward -ed")
plt.colorbar(im0, ax=axes[0], shrink=0.6)
im1 = axes[1].imshow(head_ness_mean, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm)
axes[1].set_xlabel("Head"); axes[1].set_ylabel("Layer"); axes[1].set_title("DLA toward -ness")
plt.colorbar(im1, ax=axes[1], shrink=0.6)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "headwise_dla_ness.png", dpi=150)
plt.savefig(FIGURES_DIR / "headwise_dla_ness.pdf", dpi=150)
plt.close()

# Figure: Ablation impact for -ness pair
fig, ax = plt.subplots(figsize=(8, 5))
xp = np.arange(2)
w = 0.35
ax.bar(xp - w/2,
       [d_n["ablate_ness"]["drop_ness"], d_n["ablate_ness"]["drop_ed"]],
       w, label="Ablate ness-selective", color="#27ae60", alpha=0.85)
ax.bar(xp + w/2,
       [d_n["ablate_ed"]["drop_ness"], d_n["ablate_ed"]["drop_ed"]],
       w, label="Ablate ed-selective", color="#3498db", alpha=0.85)
ax.set_xticks(xp)
ax.set_xticklabels(["Drop in -ness", "Drop in -ed"])
ax.set_ylabel("Logit drop")
ax.set_title("Cross-suffix ablation: -ed vs -ness")
ax.legend()
ax.axhline(y=0, color="black", linewidth=0.5)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "ablation_impact_ness.png", dpi=150)
plt.savefig(FIGURES_DIR / "ablation_impact_ness.pdf", dpi=150)
plt.close()

# Figure: Summary comparison table (both pairs side by side)
fig, ax = plt.subplots(figsize=(10, 4))
ax.axis('off')
table_data = [
    ["Metric", "-ed / -ly", "-ed / -ness"],
    ["Layer Attn corr", f"{ac_ly:.3f} [{ac_ly_lo:.2f}, {ac_ly_hi:.2f}]",
     f"{ac_n:.3f} [{ac_lo:.2f}, {ac_hi:.2f}]"],
    ["Layer MLP corr", f"{mc_ly:.3f} [{mc_ly_lo:.2f}, {mc_ly_hi:.2f}]",
     f"{mc_n:.3f} [{mc_lo:.2f}, {mc_hi:.2f}]"],
    ["Head-level corr", f"{gc_ly:.3f} [{gc_ly_lo:.2f}, {gc_ly_hi:.2f}]",
     f"{gc_n:.3f} [{gc_lo:.2f}, {gc_hi:.2f}]"],
    ["Top-50 Jaccard", f"{orig['phase3']['top50_jaccard']:.3f}", f"{jaccard_n:.3f}"],
    ["Per-stem corr", f"{msc_ly:.3f} ± {sec_ly:.3f}", f"{msc_n:.3f} ± {sec_n:.3f}"],
]
table = ax.table(cellText=table_data, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.5)
for i in range(3):
    table[0, i].set_facecolor('#4472C4')
    table[0, i].set_text_props(color='white', fontweight='bold')
plt.title("Comparison: -ed/-ly vs -ed/-ness", fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig(FIGURES_DIR / "comparison_table.png", dpi=150, bbox_inches='tight')
plt.close()

print("\n" + "=" * 60)
print("ALL DONE! Figures saved to", FIGURES_DIR)
print("Results saved to", RESULTS_DIR / "ness_results.json")
print("=" * 60)
