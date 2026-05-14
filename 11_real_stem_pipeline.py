"""
11_real_stem_pipeline.py
Run the full 4-phase pipeline using REAL verb stems for -ed (instead of nonce).
This allows direct comparison: are the head-level DLA profiles different 
when using nonce vs real stems for -ed?
If the profiles are similar -> the nonce/real asymmetry doesn't matter much.
If different -> the asymmetry is a real confound.
"""
import torch
import json
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr

RESULTS_DIR = Path(__file__).parent / "results"

print("Loading Gemma-2-2b with TransformerLens...")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gemma-2-2b", dtype=torch.float16)
device = model.cfg.device
n_layers = model.cfg.n_layers
n_heads = model.cfg.n_heads

ed_tok = 509
ly_tok = 605

# ── REAL verb stems for -ed (bare stems, same as Phase 1) ───
real_verb_stems = [
    "walk", "climb", "talk", "jump", "laugh",
    "push", "pull", "shout", "scream", "cook",
    "clean", "paint", "sketch", "twist", "march",
    "rush", "crash", "splash", "smash", "flash",
    "wash", "reach", "kick", "knock", "park",
    "pick", "press", "stretch", "scratch", "watch",
]

# ── REAL adjective stems for -ly (same as original pipeline) ─
real_adj_stems = [
    "firm", "strict", "fair", "calm", "proud",
    "deep", "poor", "rough", "brief", "bold",
    "glad", "keen", "fond", "grim", "plain",
    "mild", "vast", "rare", "mere", "pure",
    "wise", "harsh", "swift", "clear", "sharp",
    "steep", "dull", "blunt", "crude", "dense",
]

# ── NONCE stems for -ed (same as original pipeline) ─────────
nonce_stems_ed = [
    "blick", "flimp", "snarp", "twick", "plarg",
    "breld", "sprill", "frunt", "dwing", "blort",
    "trusk", "glamp", "sneld", "plirk", "frumb",
    "brask", "spong", "twang", "clomb", "fleng",
    "crulb", "splaft", "prind", "trave", "skorp",
    "glint", "drunt", "splick", "gramp", "blund",
]
nonce_ed = [f"Yesterday he walked and {s}" for s in nonce_stems_ed]

print(f"Real verb stems: {len(real_verb_stems)}")
print(f"Real adj stems: {len(real_adj_stems)}")
print(f"Nonce ed stems: {len(nonce_ed)}")

# ── Helpers ─────────────────────────────────────────────────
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

# ══════════════════════════════════════════════════════════════
# PHASE 3: Headwise DLA for REAL verb stems
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("Computing headwise DLA: REAL verb stems -> -ed")
print("=" * 60)
all_head_ed_real = compute_head_dla(real_verb_stems, ed_tok)  # (30, 26, 8)
head_ed_real = all_head_ed_real.mean(axis=0)
print(f"  Done. Shape: {head_ed_real.shape}")

print("\nComputing headwise DLA: NONCE stems -> -ed")
all_head_ed_nonce = compute_head_dla(nonce_ed, ed_tok)  # (30, 26, 8)
head_ed_nonce = all_head_ed_nonce.mean(axis=0)
print(f"  Done. Shape: {head_ed_nonce.shape}")

print("\nComputing headwise DLA: REAL adj stems -> -ly")
all_head_ly = compute_head_dla(real_adj_stems, ly_tok)  # (30, 26, 8)
head_ly = all_head_ly.mean(axis=0)
print(f"  Done. Shape: {head_ly.shape}")

# ══════════════════════════════════════════════════════════════
# COMPARISON 1: Nonce-ed DLA profile vs Real-ed DLA profile
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("COMPARISON: Nonce-ed vs Real-ed head profiles")
print("=" * 60)
r_nonce_real, p_nonce_real = pearsonr(head_ed_nonce.flatten(), head_ed_real.flatten())
print(f"  Pearson r: {r_nonce_real:.3f} (p={p_nonce_real:.6f})")

# Top-50 overlap
top50_nonce = set(np.argsort(head_ed_nonce.flatten())[-50:])
top50_real = set(np.argsort(head_ed_real.flatten())[-50:])
jaccard_nonce_real = len(top50_nonce & top50_real) / len(top50_nonce | top50_real)
print(f"  Top-50 Jaccard (nonce vs real): {jaccard_nonce_real:.3f}")

# ══════════════════════════════════════════════════════════════
# COMPARISON 2: Real-ed vs Real-ly (all real stems)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("COMPARISON: Real-ed vs Real-ly head profiles (fully symmetric)")
print("=" * 60)
r_real_ed_ly, p_real_ed_ly = pearsonr(head_ed_real.flatten(), head_ly.flatten())
print(f"  Pearson r: {r_real_ed_ly:.3f} (p={p_real_ed_ly:.6f})")

top50_ed_real = set(np.argsort(head_ed_real.flatten())[-50:])
top50_ly = set(np.argsort(head_ly.flatten())[-50:])
jaccard_real_ed_ly = len(top50_ed_real & top50_ly) / len(top50_ed_real | top50_ly)
print(f"  Top-50 Jaccard (real-ed vs real-ly): {jaccard_real_ed_ly:.3f}")

# Per-stem correlation for real-ed vs real-ly
stem_corrs_real = []
for i in range(30):
    r, _ = pearsonr(all_head_ed_real[i].flatten(), all_head_ly[i].flatten())
    stem_corrs_real.append(r)
msc_real = np.mean(stem_corrs_real)
sec_real = np.std(stem_corrs_real) / np.sqrt(30)
print(f"  Per-stem corr (real-ed vs real-ly): {msc_real:.3f} ± {sec_real:.3f}")

# ══════════════════════════════════════════════════════════════
# COMPARISON 3: Nonce-ed vs Real-ly (original asymmetric design)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("COMPARISON: Nonce-ed vs Real-ly (original asymmetric)")
print("=" * 60)
r_nonce_ed_ly, p_nonce_ed_ly = pearsonr(head_ed_nonce.flatten(), head_ly.flatten())
print(f"  Pearson r: {r_nonce_ed_ly:.3f} (p={p_nonce_ed_ly:.6f})")

top50_nonce_ed = set(np.argsort(head_ed_nonce.flatten())[-50:])
jaccard_nonce_ed_ly = len(top50_nonce_ed & top50_ly) / len(top50_nonce_ed | top50_ly)
print(f"  Top-50 Jaccard (nonce-ed vs real-ly): {jaccard_nonce_ed_ly:.3f}")

# ══════════════════════════════════════════════════════════════
# SELECTIVE HEAD OVERLAP: Real vs Nonce
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SELECTIVE HEADS: stability across nonce vs real")
print("=" * 60)
# Ed-selective heads (real)
ed_sel_real = head_ed_real - head_ly
ed_idx_real = list(zip(*np.unravel_index(np.argsort(ed_sel_real.flatten())[-10:], (n_layers, n_heads))))
# Ed-selective heads (nonce)
ed_sel_nonce = head_ed_nonce - head_ly
ed_idx_nonce = list(zip(*np.unravel_index(np.argsort(ed_sel_nonce.flatten())[-10:], (n_layers, n_heads))))

ed_set_real = set(tuple(x) for x in ed_idx_real)
ed_set_nonce = set(tuple(x) for x in ed_idx_nonce)
ed_overlap = len(ed_set_real & ed_set_nonce)
ed_jaccard = len(ed_set_real & ed_set_nonce) / len(ed_set_real | ed_set_nonce)

print(f"  Ed-selective (real stems):  {sorted(ed_set_real)}")
print(f"  Ed-selective (nonce stems): {sorted(ed_set_nonce)}")
print(f"  Overlap: {ed_overlap}/10, Jaccard: {ed_jaccard:.3f}")

# Ly-selective heads (real vs nonce ed)
ly_sel_real = head_ly - head_ed_real
ly_idx_real = list(zip(*np.unravel_index(np.argsort(ly_sel_real.flatten())[-10:], (n_layers, n_heads))))
ly_sel_nonce = head_ly - head_ed_nonce
ly_idx_nonce = list(zip(*np.unravel_index(np.argsort(ly_sel_nonce.flatten())[-10:], (n_layers, n_heads))))

ly_set_real = set(tuple(x) for x in ly_idx_real)
ly_set_nonce = set(tuple(x) for x in ly_idx_nonce)
ly_overlap = len(ly_set_real & ly_set_nonce)
ly_jaccard = len(ly_set_real & ly_set_nonce) / len(ly_set_real | ly_set_nonce)

print(f"  Ly-selective (vs real-ed):  {sorted(ly_set_real)}")
print(f"  Ly-selective (vs nonce-ed): {sorted(ly_set_nonce)}")
print(f"  Overlap: {ly_overlap}/10, Jaccard: {ly_jaccard:.3f}")

# ══════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════
results = {
    "nonce_vs_real_ed": {
        "pearson_r": float(r_nonce_real),
        "pearson_p": float(p_nonce_real),
        "top50_jaccard": float(jaccard_nonce_real),
    },
    "real_ed_vs_real_ly": {
        "pearson_r": float(r_real_ed_ly),
        "pearson_p": float(p_real_ed_ly),
        "top50_jaccard": float(jaccard_real_ed_ly),
        "per_stem_mean": float(msc_real),
        "per_stem_se": float(sec_real),
    },
    "nonce_ed_vs_real_ly": {
        "pearson_r": float(r_nonce_ed_ly),
        "pearson_p": float(p_nonce_ed_ly),
        "top50_jaccard": float(jaccard_nonce_ed_ly),
    },
    "selective_heads": {
        "ed_sel_real": [[int(l), int(h)] for l, h in ed_idx_real],
        "ed_sel_nonce": [[int(l), int(h)] for l, h in ed_idx_nonce],
        "ed_overlap": int(ed_overlap),
        "ed_jaccard": float(ed_jaccard),
        "ly_sel_vs_real": [[int(l), int(h)] for l, h in ly_idx_real],
        "ly_sel_vs_nonce": [[int(l), int(h)] for l, h in ly_idx_nonce],
        "ly_overlap": int(ly_overlap),
        "ly_jaccard": float(ly_jaccard),
    },
}

with open(RESULTS_DIR / "real_stem_comparison.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {RESULTS_DIR / 'real_stem_comparison.json'}")

# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"\n{'Comparison':40s} {'r':>8s} {'Jaccard':>8s}")
print("-" * 60)
print(f"{'Nonce-ed vs Real-ed (same suffix)':40s} {r_nonce_real:>+8.3f} {jaccard_nonce_real:>8.3f}")
print(f"{'Real-ed vs Real-ly (symmetric)':40s} {r_real_ed_ly:>+8.3f} {jaccard_real_ed_ly:>8.3f}")
print(f"{'Nonce-ed vs Real-ly (asymmetric)':40s} {r_nonce_ed_ly:>+8.3f} {jaccard_nonce_ed_ly:>8.3f}")
print(f"\nEd-selective head stability (nonce vs real): {ed_overlap}/10 overlap, Jaccard={ed_jaccard:.3f}")
print(f"Ly-selective head stability (nonce vs real): {ly_overlap}/10 overlap, Jaccard={ly_jaccard:.3f}")
print("\nInterpretation:")
print("If Real-ed vs Real-ly shows similar divergence as Nonce-ed vs Real-ly,")
print("then the nonce/real asymmetry is NOT driving the head-level divergence.")
print("\nALL DONE!")
