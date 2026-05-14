"""
10_ablation_controls.py
Random-baseline ablation + Mean-ablation for both suffix pairs.
Addresses the two main methodological gaps:
1. Is the ablation effect specific to selective heads, or does any 10-head ablation cause similar drops?
2. Does mean ablation produce the same pattern as zero ablation?
"""
import torch
import json
import numpy as np
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"

# ── Load model ──────────────────────────────────────────────
print("Loading Gemma-2-2b with TransformerLens...")
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained("gemma-2-2b", dtype=torch.float16)
device = model.cfg.device
n_layers = model.cfg.n_layers
n_heads = model.cfg.n_heads

ed_tok = 509
ly_tok = 605
ness_tok = 1746

# ── Prompts (same as final pipeline) ────────────────────────
nonce_stems_ed = [
    "blick", "flimp", "snarp", "twick", "plarg",
    "breld", "sprill", "frunt", "dwing", "blort",
    "trusk", "glamp", "sneld", "plirk", "frumb",
    "brask", "spong", "twang", "clomb", "fleng",
    "crulb", "splaft", "prind", "trave", "skorp",
    "glint", "drunt", "splick", "gramp", "blund",
]
nonce_ed = [f"Yesterday he walked and {s}" for s in nonce_stems_ed]

adj_stems_ly = [
    "firm", "strict", "fair", "calm", "proud",
    "deep", "poor", "rough", "brief", "bold",
    "glad", "keen", "fond", "grim", "plain",
    "mild", "vast", "rare", "mere", "pure",
    "wise", "harsh", "swift", "clear", "sharp",
    "steep", "dull", "blunt", "crude", "dense",
]
nonce_ly = adj_stems_ly

adj_stems_ness = [
    "sad", "soft", "bold", "calm", "cold",
    "fair", "fond", "glad", "hard", "keen",
    "loud", "mild", "neat", "rich", "weak",
    "wild", "warm", "sharp", "rough", "tough",
    "sweet", "slim", "stiff", "swift", "vast",
    "mad", "just", "frank", "eager", "proud",
]
nonce_ness = [f"sadness and {s}" for s in adj_stems_ness]

# ── Load selective heads from prior results ─────────────────
with open(RESULTS_DIR / "final_results.json") as f:
    orig = json.load(f)
with open(RESULTS_DIR / "ness_results.json") as f:
    ness = json.load(f)

ed_heads_ly = [tuple(x) for x in orig["phase4"]["ed_heads"]]
ly_heads = [tuple(x) for x in orig["phase4"]["ly_heads"]]
ed_heads_ness = [tuple(x) for x in ness["ness_pair"]["phase4"]["ed_heads"]]
ness_heads = [tuple(x) for x in ness["ness_pair"]["phase4"]["ness_heads"]]

print(f"ed-selective (vs ly): {ed_heads_ly}")
print(f"ly-selective: {ly_heads}")
print(f"ed-selective (vs ness): {ed_heads_ness}")
print(f"ness-selective: {ness_heads}")

# ── Helpers ─────────────────────────────────────────────────
def get_mean_logit(prompts, token_id):
    return np.mean([model(p)[0, -1, token_id].item() for p in prompts])

def zero_ablate_and_measure(prompts, token_id, heads):
    """Zero-ablate: replace head output with zeros."""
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

def compute_mean_activations(prompts, heads):
    """Compute mean activation for each head across all prompts."""
    mean_acts = {}
    for (l, h) in heads:
        acts = []
        for p in prompts:
            _, cache = model.run_with_cache(p)
            z = cache[f"blocks.{l}.attn.hook_z"][0, -1, h, :]  # (d_head,)
            acts.append(z.detach().cpu())
        mean_acts[(l, h)] = torch.stack(acts).mean(dim=0)
    return mean_acts

def mean_ablate_and_measure(prompts, token_id, heads, mean_acts):
    """Mean-ablate: replace head output with mean activation."""
    layer_heads = {}
    for (l, h) in heads:
        layer_heads.setdefault(l, []).append(h)
    
    def make_mean_hook(hs, layer):
        def fn(v, hook):
            for h in hs:
                v[:, -1, h, :] = mean_acts[(layer, h)].to(v.device)
            return v
        return fn
    vals = []
    for p in prompts:
        hooks = [(f"blocks.{l}.attn.hook_z", make_mean_hook(hs, l)) for l, hs in layer_heads.items()]
        logits = model.run_with_hooks(p, fwd_hooks=hooks)[:, -1, :]
        vals.append(logits[0, token_id].item())
    return np.mean(vals)

# ══════════════════════════════════════════════════════════════
# BASELINES
# ══════════════════════════════════════════════════════════════
print("\n=== Computing baselines ===")
b_ed = get_mean_logit(nonce_ed, ed_tok)
b_ly = get_mean_logit(nonce_ly, ly_tok)
b_ness = get_mean_logit(nonce_ness, ness_tok)
print(f"  Baseline ed: {b_ed:.3f}")
print(f"  Baseline ly: {b_ly:.3f}")
print(f"  Baseline ness: {b_ness:.3f}")

# ══════════════════════════════════════════════════════════════
# RANDOM BASELINE ABLATION (10 runs of 10 random heads)
# ══════════════════════════════════════════════════════════════
print("\n=== Random baseline ablation (10 runs x 10 heads) ===")
rng = np.random.RandomState(42)
all_heads = [(l, h) for l in range(n_layers) for h in range(n_heads)]

random_drops_ed = []
random_drops_ly = []
random_drops_ness = []

for run in range(10):
    rand_idx = rng.choice(len(all_heads), 10, replace=False)
    rand_heads = [all_heads[i] for i in rand_idx]
    
    abl_ed = zero_ablate_and_measure(nonce_ed, ed_tok, rand_heads)
    abl_ly = zero_ablate_and_measure(nonce_ly, ly_tok, rand_heads)
    abl_ness = zero_ablate_and_measure(nonce_ness, ness_tok, rand_heads)
    
    random_drops_ed.append(b_ed - abl_ed)
    random_drops_ly.append(b_ly - abl_ly)
    random_drops_ness.append(b_ness - abl_ness)
    
    print(f"  Run {run+1}/10: drop_ed={b_ed - abl_ed:.3f}, drop_ly={b_ly - abl_ly:.3f}, drop_ness={b_ness - abl_ness:.3f}")

print(f"\n  Random baseline (ed):   mean={np.mean(random_drops_ed):.3f} ± {np.std(random_drops_ed):.3f}")
print(f"  Random baseline (ly):   mean={np.mean(random_drops_ly):.3f} ± {np.std(random_drops_ly):.3f}")
print(f"  Random baseline (ness): mean={np.mean(random_drops_ness):.3f} ± {np.std(random_drops_ness):.3f}")

# ══════════════════════════════════════════════════════════════
# MEAN ABLATION for selective heads
# ══════════════════════════════════════════════════════════════
print("\n=== Mean ablation for selective heads ===")

# Compute mean activations for all relevant heads
print("  Computing mean activations for ed-selective heads (vs ly)...")
mean_acts_ed_ly = compute_mean_activations(nonce_ed, ed_heads_ly)
print("  Computing mean activations for ly-selective heads...")
mean_acts_ly = compute_mean_activations(nonce_ly, ly_heads)
print("  Computing mean activations for ed-selective heads (vs ness)...")
mean_acts_ed_ness = compute_mean_activations(nonce_ed, ed_heads_ness)
print("  Computing mean activations for ness-selective heads...")
mean_acts_ness = compute_mean_activations(nonce_ness, ness_heads)

# Mean-ablate ed-selective heads (ly pair)
ma_ed_ed_ly = mean_ablate_and_measure(nonce_ed, ed_tok, ed_heads_ly, mean_acts_ed_ly)
ma_ed_ly_ly = mean_ablate_and_measure(nonce_ly, ly_tok, ed_heads_ly, mean_acts_ed_ly)
print(f"\n  Mean-ablate ed-sel (ly pair): drop_ed={b_ed - ma_ed_ed_ly:.3f}, drop_ly={b_ly - ma_ed_ly_ly:.3f}")

# Mean-ablate ly-selective heads
ma_ly_ly = mean_ablate_and_measure(nonce_ly, ly_tok, ly_heads, mean_acts_ly)
ma_ly_ed = mean_ablate_and_measure(nonce_ed, ed_tok, ly_heads, mean_acts_ly)
print(f"  Mean-ablate ly-sel: drop_ly={b_ly - ma_ly_ly:.3f}, drop_ed={b_ed - ma_ly_ed:.3f}")

# Mean-ablate ed-selective heads (ness pair)
ma_ed_ed_ness = mean_ablate_and_measure(nonce_ed, ed_tok, ed_heads_ness, mean_acts_ed_ness)
ma_ed_ness_ness = mean_ablate_and_measure(nonce_ness, ness_tok, ed_heads_ness, mean_acts_ed_ness)
print(f"  Mean-ablate ed-sel (ness pair): drop_ed={b_ed - ma_ed_ed_ness:.3f}, drop_ness={b_ness - ma_ed_ness_ness:.3f}")

# Mean-ablate ness-selective heads
ma_ness_ness = mean_ablate_and_measure(nonce_ness, ness_tok, ness_heads, mean_acts_ness)
ma_ness_ed = mean_ablate_and_measure(nonce_ed, ed_tok, ness_heads, mean_acts_ness)
print(f"  Mean-ablate ness-sel: drop_ness={b_ness - ma_ness_ness:.3f}, drop_ed={b_ed - ma_ness_ed:.3f}")

# ══════════════════════════════════════════════════════════════
# SAVE RESULTS
# ══════════════════════════════════════════════════════════════
results = {
    "baselines": {"ed": float(b_ed), "ly": float(b_ly), "ness": float(b_ness)},
    "random_baseline": {
        "n_runs": 10,
        "n_heads_per_run": 10,
        "drop_ed": {"mean": float(np.mean(random_drops_ed)), "std": float(np.std(random_drops_ed)),
                     "values": [float(x) for x in random_drops_ed]},
        "drop_ly": {"mean": float(np.mean(random_drops_ly)), "std": float(np.std(random_drops_ly)),
                     "values": [float(x) for x in random_drops_ly]},
        "drop_ness": {"mean": float(np.mean(random_drops_ness)), "std": float(np.std(random_drops_ness)),
                       "values": [float(x) for x in random_drops_ness]},
    },
    "mean_ablation": {
        "ly_pair": {
            "ablate_ed_sel": {"drop_ed": float(b_ed - ma_ed_ed_ly), "drop_ly": float(b_ly - ma_ed_ly_ly)},
            "ablate_ly_sel": {"drop_ly": float(b_ly - ma_ly_ly), "drop_ed": float(b_ed - ma_ly_ed)},
        },
        "ness_pair": {
            "ablate_ed_sel": {"drop_ed": float(b_ed - ma_ed_ed_ness), "drop_ness": float(b_ness - ma_ed_ness_ness)},
            "ablate_ness_sel": {"drop_ness": float(b_ness - ma_ness_ness), "drop_ed": float(b_ed - ma_ness_ed)},
        },
    },
    "comparison": {
        "zero_ablation": {
            "ly_pair": {"ed_sel_drop_ed": float(orig["phase4"]["ablate_ed"]["drop_ed"]),
                        "ly_sel_drop_ly": float(orig["phase4"]["ablate_ly"]["drop_ly"])},
            "ness_pair": {"ed_sel_drop_ed": float(ness["ness_pair"]["phase4"]["ablate_ed"]["drop_ed"]),
                          "ness_sel_drop_ness": float(ness["ness_pair"]["phase4"]["ablate_ness"]["drop_ness"])},
        }
    }
}

with open(RESULTS_DIR / "ablation_controls.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {RESULTS_DIR / 'ablation_controls.json'}")

# ══════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("SUMMARY: Zero vs Mean vs Random Ablation")
print("=" * 60)
print(f"\n{'':20s} {'Zero-Abl':>12s} {'Mean-Abl':>12s} {'Random':>12s}")
print("-" * 60)
print(f"{'ed-sel → ed (ly)':20s} {orig['phase4']['ablate_ed']['drop_ed']:>+12.3f} {b_ed - ma_ed_ed_ly:>+12.3f} {np.mean(random_drops_ed):>+12.3f}")
print(f"{'ly-sel → ly':20s} {orig['phase4']['ablate_ly']['drop_ly']:>+12.3f} {b_ly - ma_ly_ly:>+12.3f} {np.mean(random_drops_ly):>+12.3f}")
print(f"{'ed-sel → ed (ness)':20s} {ness['ness_pair']['phase4']['ablate_ed']['drop_ed']:>+12.3f} {b_ed - ma_ed_ed_ness:>+12.3f} {np.mean(random_drops_ed):>+12.3f}")
print(f"{'ness-sel → ness':20s} {ness['ness_pair']['phase4']['ablate_ness']['drop_ness']:>+12.3f} {b_ness - ma_ness_ness:>+12.3f} {np.mean(random_drops_ness):>+12.3f}")
print(f"\nRandom baseline: ed={np.mean(random_drops_ed):+.3f}±{np.std(random_drops_ed):.3f}, ly={np.mean(random_drops_ly):+.3f}±{np.std(random_drops_ly):.3f}, ness={np.mean(random_drops_ness):+.3f}±{np.std(random_drops_ness):.3f}")
print("\nALL DONE!")
