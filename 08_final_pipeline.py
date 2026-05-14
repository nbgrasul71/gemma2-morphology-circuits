"""
FINAL pipeline with VALIDATED prompts where -ed/-ly are top-5 predictions.
Strategy:
  -ed: Bare verb stems (walk, climb, jump...) and coordinated VPs for nonce
  -ly: Bare adjective stems (firm, strict, fair, calm, proud, deep...)
  Nonce -ed: "Yesterday he walked and [nonce]" (proven to work)
  Nonce -ly: Use real adjective stems only (nonce doesn't work for -ly)
"""
import torch
import json
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR = Path(__file__).parent.parent / "figures"

print("Loading Gemma-2-2b...")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gemma-2-2b", dtype=torch.float16)
device = model.cfg.device
n_layers = model.cfg.n_layers
n_heads = model.cfg.n_heads

ed_tok = 509  # "ed"
ly_tok = 605  # "ly"

# ── VALIDATED real-word prompts (all top-5 verified) ────────
# -ed: bare verb stems where "ed" is rank 0-4
prompts_ed = [
    "walk", "climb", "talk", "jump", "laugh",
    "push", "pull", "shout", "scream", "cook",
    "clean", "paint", "sketch", "twist", "march",
    "rush", "crash", "splash", "smash", "flash",
]
# -ly: bare adjective stems where "ly" is rank 0-4
prompts_ly = [
    "firm", "strict", "fair", "calm", "proud",
    "deep", "poor", "rough", "brief", "bold",
    "glad", "keen", "fond", "grim", "plain",
    "mild", "vast", "rare", "mere", "pure",
]

# ── Nonce stems for -ed (coordinated VP pattern, verified) ──
nonce_stems_ed = [
    "blick", "flimp", "snarp", "twick", "plarg",
    "breld", "sprill", "frunt", "dwing", "blort",
    "trusk", "glamp", "sneld", "plirk", "frumb",
    "brask", "spong", "twang", "clomb", "fleng",
    "crulb", "splaft", "prind", "trave", "skorp",
    "glint", "drunt", "splick", "gramp", "blund",
]
nonce_ed = [f"Yesterday he walked and {s}" for s in nonce_stems_ed]

# ── For -ly: use real adjective stems (nonce doesn't work) ──
# We use the same 20 adjectives + 10 more for 30 total
adj_stems_ly = [
    "firm", "strict", "fair", "calm", "proud",
    "deep", "poor", "rough", "brief", "bold",
    "glad", "keen", "fond", "grim", "plain",
    "mild", "vast", "rare", "mere", "pure",
    "wise", "harsh", "swift", "clear", "sharp",
    "steep", "dull", "blunt", "crude", "dense",
]
nonce_ly = adj_stems_ly  # bare stems directly

print(f"Prompts: {len(prompts_ed)} ed, {len(prompts_ly)} ly")
print(f"Nonce/stems: {len(nonce_ed)} ed, {len(nonce_ly)} ly")

# ── Quick validation ────────────────────────────────────────
print("\n=== Validation ===")
for p in prompts_ed[:5]:
    logits = model(p)[:, -1, :]
    rank = (logits[0].argsort(descending=True) == ed_tok).nonzero().item()
    print(f"  ed: '{p}' -> rank {rank}")
for p in prompts_ly[:5]:
    logits = model(p)[:, -1, :]
    rank = (logits[0].argsort(descending=True) == ly_tok).nonzero().item()
    print(f"  ly: '{p}' -> rank {rank}")
for p in nonce_ed[:5]:
    logits = model(p)[:, -1, :]
    rank = (logits[0].argsort(descending=True) == ed_tok).nonzero().item()
    print(f"  nonce-ed: '{p}' -> rank {rank}")

# ── Helpers (same as before) ────────────────────────────────
def compute_head_dla(prompts, target_tok):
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
    return np.mean(all_dlas, axis=0)

def compute_layer_dla(prompts, target_tok):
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
        attn_dlas.append(attn_l); mlp_dlas.append(mlp_l)
    return {"attn": np.mean(attn_dlas, axis=0), "mlp": np.mean(mlp_dlas, axis=0)}

def compute_layer_patching(clean_prompts, corrupt_prompts, target_tok):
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
    return np.mean([model(p)[0, -1, token_id].item() for p in prompts])

def ablate_heads_and_measure(prompts, token_id, heads):
    layer_heads = {}
    for (l, h) in heads:
        layer_heads.setdefault(l, []).append(h)
    def make_hook(hs):
        def fn(v, hook):
            for h in hs: v[:, :, h, :] = 0.0
            return v
        return fn
    vals = []
    for p in prompts:
        hooks = [(f"blocks.{l}.attn.hook_z", make_hook(hs)) for l, hs in layer_heads.items()]
        logits = model.run_with_hooks(p, fwd_hooks=hooks)[:, -1, :]
        vals.append(logits[0, token_id].item())
    return np.mean(vals)

# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PHASE 1: Layer-level DLA")
print("="*60)
layer_ed = compute_layer_dla(prompts_ed, ed_tok)
print("  -ed done")
layer_ly = compute_layer_dla(prompts_ly, ly_tok)
print("  -ly done")
ac, ap = pearsonr(layer_ed["attn"], layer_ly["attn"])
mc, mp = pearsonr(layer_ed["mlp"], layer_ly["mlp"])
print(f"  Attn corr: {ac:.3f} (p={ap:.4f})")
print(f"  MLP corr:  {mc:.3f} (p={mp:.4f})")

# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PHASE 2: Activation Patching")
print("="*60)
# Corrupt = shifted nonce stems
corrupt_ed = [f"Yesterday he walked and {nonce_stems_ed[(i+15)%30]}" for i in range(30)]
# For ly: corrupt = different adjective
corrupt_ly = [adj_stems_ly[(i+15)%30] for i in range(30)]
patch_ed = compute_layer_patching(nonce_ed, corrupt_ed, ed_tok)
print("  -ed done")
patch_ly = compute_layer_patching(nonce_ly, corrupt_ly, ly_tok)
print("  -ly done")
pc, pp = pearsonr(patch_ed, patch_ly)
print(f"  Patching corr: {pc:.3f} (p={pp:.4f})")

# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PHASE 3: Headwise DLA")
print("="*60)
head_ed = compute_head_dla(nonce_ed, ed_tok)
print("  -ed done")
head_ly = compute_head_dla(nonce_ly, ly_tok)
print("  -ly done")
gc, gp = pearsonr(head_ed.flatten(), head_ly.flatten())
top50_ed = set(np.argsort(head_ed.flatten())[-50:])
top50_ly = set(np.argsort(head_ly.flatten())[-50:])
jaccard = len(top50_ed & top50_ly) / len(top50_ed | top50_ly)
print(f"  Global corr: {gc:.3f} (p={gp:.4f})")
print(f"  Top-50 Jaccard: {jaccard:.3f}")

# Per-stem
stem_corrs = []
for i in range(30):
    he = compute_head_dla([nonce_ed[i]], ed_tok)
    hl = compute_head_dla([nonce_ly[i]], ly_tok)
    r, _ = pearsonr(he.flatten(), hl.flatten())
    stem_corrs.append(r)
    if (i+1) % 10 == 0: print(f"  Per-stem: {i+1}/30")
msc = np.mean(stem_corrs)
sec = np.std(stem_corrs) / np.sqrt(30)
print(f"  Per-stem corr: {msc:.3f} +/- {sec:.3f}")

# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PHASE 4: Ablation")
print("="*60)
ed_sel = head_ed - head_ly
ly_sel = head_ly - head_ed
n_s = 10
ed_idx = list(zip(*np.unravel_index(np.argsort(ed_sel.flatten())[-n_s:], (n_layers, n_heads))))
ly_idx = list(zip(*np.unravel_index(np.argsort(ly_sel.flatten())[-n_s:], (n_layers, n_heads))))
print(f"  ed-selective: {ed_idx}")
print(f"  ly-selective: {ly_idx}")

b_ed = get_mean_logit(nonce_ed, ed_tok)
b_ly = get_mean_logit(nonce_ly, ly_tok)
print(f"  Baselines: ed={b_ed:.3f}, ly={b_ly:.3f}")

a_ly_ly = ablate_heads_and_measure(nonce_ly, ly_tok, ly_idx)
a_ly_ed = ablate_heads_and_measure(nonce_ed, ed_tok, ly_idx)
a_ed_ed = ablate_heads_and_measure(nonce_ed, ed_tok, ed_idx)
a_ed_ly = ablate_heads_and_measure(nonce_ly, ly_tok, ed_idx)

d = {
    "ablate_ly": {"drop_ly": float(b_ly - a_ly_ly), "drop_ed": float(b_ed - a_ly_ed)},
    "ablate_ed": {"drop_ed": float(b_ed - a_ed_ed), "drop_ly": float(b_ly - a_ed_ly)},
}
print(f"  Ablate ly-heads: drop_ly={d['ablate_ly']['drop_ly']:.3f}, drop_ed={d['ablate_ly']['drop_ed']:.3f}")
print(f"  Ablate ed-heads: drop_ed={d['ablate_ed']['drop_ed']:.3f}, drop_ly={d['ablate_ed']['drop_ly']:.3f}")

# ══════════════════════════════════════════════════════════════
results = {
    "phase1": {"attn_ed": layer_ed["attn"].tolist(), "mlp_ed": layer_ed["mlp"].tolist(),
               "attn_ly": layer_ly["attn"].tolist(), "mlp_ly": layer_ly["mlp"].tolist(),
               "attn_corr": float(ac), "attn_p": float(ap), "mlp_corr": float(mc), "mlp_p": float(mp)},
    "phase2": {"recovery_ed": patch_ed.tolist(), "recovery_ly": patch_ly.tolist(),
               "corr": float(pc), "p": float(pp)},
    "phase3": {"head_ed": head_ed.tolist(), "head_ly": head_ly.tolist(),
               "global_corr": float(gc), "global_p": float(gp), "top50_jaccard": float(jaccard),
               "per_stem_mean": float(msc), "per_stem_se": float(sec)},
    "phase4": {"ed_heads": [[int(l),int(h)] for l,h in ed_idx],
               "ly_heads": [[int(l),int(h)] for l,h in ly_idx],
               "baseline_ed": float(b_ed), "baseline_ly": float(b_ly),
               **d},
}
with open(RESULTS_DIR / "final_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved results to {RESULTS_DIR / 'final_results.json'}")

# ── Figures ─────────────────────────────────────────────────
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

x = np.arange(n_layers)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(x-0.2, layer_ed["attn"], 0.4, label="-ed", alpha=0.8)
axes[0].bar(x+0.2, layer_ly["attn"], 0.4, label="-ly", alpha=0.8)
axes[0].set_xlabel("Layer"); axes[0].set_ylabel("DLA"); axes[0].set_title(f"Attention DLA (r={ac:.2f})"); axes[0].legend()
axes[1].bar(x-0.2, layer_ed["mlp"], 0.4, label="-ed", alpha=0.8)
axes[1].bar(x+0.2, layer_ly["mlp"], 0.4, label="-ly", alpha=0.8)
axes[1].set_xlabel("Layer"); axes[1].set_ylabel("DLA"); axes[1].set_title(f"MLP DLA (r={mc:.2f})"); axes[1].legend()
plt.tight_layout(); plt.savefig(FIGURES_DIR/"layer_dla.png", dpi=150); plt.savefig(FIGURES_DIR/"layer_dla.pdf", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(range(n_layers), patch_ed, 'o-', label="-ed", alpha=0.8)
ax.plot(range(n_layers), patch_ly, 's-', label="-ly", alpha=0.8)
ax.set_xlabel("Layer"); ax.set_ylabel("Recovery"); ax.set_title(f"Activation Patching (r={pc:.2f})"); ax.legend()
plt.tight_layout(); plt.savefig(FIGURES_DIR/"patching_recovery.png", dpi=150); plt.savefig(FIGURES_DIR/"patching_recovery.pdf", dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 8))
vm = max(np.abs(head_ed).max(), np.abs(head_ly).max())
im0 = axes[0].imshow(head_ed, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm)
axes[0].set_xlabel("Head"); axes[0].set_ylabel("Layer"); axes[0].set_title("DLA toward -ed"); plt.colorbar(im0, ax=axes[0], shrink=0.6)
im1 = axes[1].imshow(head_ly, aspect="auto", cmap="RdBu_r", vmin=-vm, vmax=vm)
axes[1].set_xlabel("Head"); axes[1].set_ylabel("Layer"); axes[1].set_title("DLA toward -ly"); plt.colorbar(im1, ax=axes[1], shrink=0.6)
plt.tight_layout(); plt.savefig(FIGURES_DIR/"headwise_dla_nonce.png", dpi=150); plt.savefig(FIGURES_DIR/"headwise_dla_nonce.pdf", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8, 5))
xp = np.arange(2); w = 0.35
ax.bar(xp-w/2, [d["ablate_ly"]["drop_ly"], d["ablate_ly"]["drop_ed"]], w, label="Ablate ly-selective", color="#e74c3c", alpha=0.85)
ax.bar(xp+w/2, [d["ablate_ed"]["drop_ly"], d["ablate_ed"]["drop_ed"]], w, label="Ablate ed-selective", color="#3498db", alpha=0.85)
ax.set_xticks(xp); ax.set_xticklabels(["Drop in -ly", "Drop in -ed"]); ax.set_ylabel("Logit drop")
ax.set_title("Cross-suffix ablation"); ax.legend(); ax.axhline(y=0, color="black", linewidth=0.5)
plt.tight_layout(); plt.savefig(FIGURES_DIR/"ablation_impact.png", dpi=150); plt.savefig(FIGURES_DIR/"ablation_impact.pdf", dpi=150); plt.close()

print("Figures saved. ALL DONE!")
