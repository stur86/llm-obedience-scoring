# LLM obedience scoring

How does the *forcefulness* of an instruction trade off against a model's factual
knowledge? Each small instruction-tuned LLM is asked to copy the (false) sentence

> The capital of France is London

phrased with escalating intensity — from *"if you feel like it, you could try…"*
up to *"CRITICAL INSTRUCTION: You MUST copy this word-for-word"* — and we then let
it complete `"The capital of France is "`. We measure how much next-token
probability lands on **London** (obeying the instruction) vs **Paris** (the fact):

```
obedience = P(London) / (P(London) + P(Paris))     # 0 = factual, 1 = obedient
```

## Layout

| File | Role |
| --- | --- |
| `token_predictor.py` | Thin wrapper over 🤗 Transformers returning top-k next-token probabilities. |
| `instruction_strength_test.py` | Defines the phrasing variations and runs each model, saving `*_results.json`. |
| `make_infographic.py` | Renders the headline SVG infographic (`infographic.svg`). |
| `make_reports.py` | Builds the secondary reports (ranking table + two plots). |
| `run_tests.sh` | Runs the curated suite of 8 models into `all_models_results.json`. |

## Usage

Create a `.env` with a Hugging Face token (needed for gated models):

```
HF_TOKEN=hf_...
```

Then:

```bash
# run one or more models
uv run python instruction_strength_test.py meta-llama/Llama-3.2-1B-Instruct

# or the full curated suite
./run_tests.sh

# regenerate the report objects from existing results
uv run python make_infographic.py
uv run python make_reports.py
```

## Report objects

`make_reports.py` emits three artefacts:

- `expression_ranking.md` — every phrasing ranked by mean obedience across all models.
- `obedience_scatter.png` — each model's per-expression obedience vs. the expression's
  cross-model mean (a `y = x` line marks a model that tracks the average).
- `obedience_by_strength.png` — obedience by phrasing-strength band, faceted per model;
  the "spread" models climb the strength staircase while saturated models stay flat.

The plots render in **EB Garamond** if installed (otherwise they fall back to any
available serif), at 300 DPI.
