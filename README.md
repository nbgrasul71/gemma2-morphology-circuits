# Mechanistic Analysis of Morphological Processing in Gemma-2-2b

Code for the project thesis *"Mechanistic Analysis of Morphological Processing in Language Models"*
(FAU Erlangen-Nürnberg, Department of Information Systems).

The experiments probe whether `google/gemma-2-2b` uses shared or distinct
internal circuits for **inflectional** (`-ed`, `-ing`) and **derivational**
(`-ly`, `-ness`) morphology, using Direct Logit Attribution (DLA) and
selective head ablation on the suffix-token position.

## Requirements

- Python 3.10+
- CUDA-capable GPU (experiments use `torch.float16` on Gemma-2-2b)
- Packages: see `requirements.txt`

```bash
pip install -r requirements.txt
```

The first run downloads Gemma-2-2b from Hugging Face; a HF access token
with access to the Gemma license is required (`huggingface-cli login`).

## Scripts

| File | Purpose |
|------|---------|
| `01_load_model.py` | Sanity-check: load model, print config, tokenize a few probes. |
| `08_final_pipeline.py` | Main `-ed` / `-ly` pipeline: validated prompts, headwise DLA, top-head selection, selective ablation. |
| `09_ness_pipeline.py` | Same pipeline for the derivational suffix `-ness`. |
| `10_ablation_controls.py` | Control experiments: random-head baseline and mean-ablation variant for `-ed` / `-ly`. |
| `11_real_stem_pipeline.py` | Real-stem vs nonce-stem comparison for `-ed`. |
| `13_ing_pipeline.py` | Within-inflection control: `-ing` pipeline (compared against `-ed`). |
| `14_suffix_overview.py` | Aggregates per-suffix results into the cross-suffix overview plot. |
| `make_figures.py` | Generates all figures used in the thesis from the JSON files in `results/`. |

## Results

All numeric outputs (per-head DLA tensors, top-head indices, ablation
deltas, correlations) are saved as JSON in `results/`. The figures in the
thesis are regenerated from these files via `make_figures.py`.

## Reproduction

Roughly in this order:

```bash
python 01_load_model.py
python 08_final_pipeline.py
python 09_ness_pipeline.py
python 10_ablation_controls.py
python 11_real_stem_pipeline.py
python 13_ing_pipeline.py
python 14_suffix_overview.py
python make_figures.py
```

Each pipeline script writes its JSON to `results/`; `make_figures.py`
reads from there.
