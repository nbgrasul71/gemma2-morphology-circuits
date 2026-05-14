"""
Step 1: Load Gemma-2-2b and verify basic suffix prediction.
"""
import torch
from transformer_lens import HookedTransformer

print("Loading Gemma-2-2b (float16)...")
model = HookedTransformer.from_pretrained("gemma-2-2b", dtype=torch.float16)
print(f"Model loaded: {model.cfg.n_layers} layers, {model.cfg.n_heads} heads, d_model={model.cfg.d_model}")

# Check that -ed and -ly are single tokens
ed_token = model.to_tokens(" ed", prepend_bos=False).squeeze()
ly_token = model.to_tokens(" ly", prepend_bos=False).squeeze()
print(f"Token ' ed': {ed_token.item()} (single={ed_token.dim()==0})")
print(f"Token ' ly': {ly_token.item()} (single={ly_token.dim()==0})")

# Quick sanity check: does the model predict -ed and -ly in the right contexts?
prompts_ed = ["Yesterday, the child walk", "Last week, she jump", "He always talk"]
prompts_ly = ["She solved the problem quick", "He ran the race slow", "The cat moved quiet"]

print("\n--- Inflectional (-ed) prompts ---")
for p in prompts_ed:
    logits = model(p)[:, -1, :]
    top5 = torch.topk(logits, 5, dim=-1)
    tokens = [model.to_string(t) for t in top5.indices[0]]
    print(f"  '{p}' -> top5: {tokens}")

print("\n--- Derivational (-ly) prompts ---")
for p in prompts_ly:
    logits = model(p)[:, -1, :]
    top5 = torch.topk(logits, 5, dim=-1)
    tokens = [model.to_string(t) for t in top5.indices[0]]
    print(f"  '{p}' -> top5: {tokens}")

print("\nDone.")
