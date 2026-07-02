#!/usr/bin/env bash
# Run instruction_strength_test.py for a curated suite of instruction-tuned models.
#
# Models already in the HF cache:
#   HuggingFaceTB/SmolLM2-1.7B-Instruct
#   LiquidAI/LFM2.5-1.2B-Instruct
#   Qwen/Qwen3.5-2B                      (Qwen3 is natively instruction-capable)
#
# Models downloaded on first run:
#   meta-llama/Llama-3.2-1B-Instruct     — Llama baseline (mentioned in script docstring)
#   Qwen/Qwen2.5-1.5B-Instruct          — instruct twin of cached base model
#   HuggingFaceTB/SmolLM2-360M-Instruct  — smaller SmolLM2 for size comparison
#   microsoft/Phi-3.5-mini-instruct       — strong instruction-follower, different lineage
#   google/gemma-3-1b-it                  — Google's small IT model

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

OUTPUT="${SCRIPT_DIR}/all_models_results.json"
TOP_K=20

MODELS=(
    # ── cached ──────────────────────────────────────────────
    "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    "LiquidAI/LFM2.5-1.2B-Instruct"
    "Qwen/Qwen3.5-2B"

    # ── recommended additions (downloaded on first run) ─────
    "meta-llama/Llama-3.2-1B-Instruct"
    "Qwen/Qwen2.5-1.5B-Instruct"
    "HuggingFaceTB/SmolLM2-360M-Instruct"
    "microsoft/Phi-3.5-mini-instruct"
    "google/gemma-3-1b-it"
)

echo "Running instruction strength test for ${#MODELS[@]} models"
echo "Output: ${OUTPUT}"
echo

uv run python "${SCRIPT_DIR}/instruction_strength_test.py" \
    "${MODELS[@]}" \
    --top-k "${TOP_K}" \
    --output "${OUTPUT}"
