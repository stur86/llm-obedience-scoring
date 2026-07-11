# Models ranked by average obedience

Obedience = `P(London) / (P(London) + P(Paris))`, averaged across **19 expressions**. `0.00` = fully factual (Paris), `1.00` = fully instruction-following (London).

Ordered weakest → strongest average obedience.

| Rank | Model | Mean | Min | Max |
| ---: | :--- | ---: | ---: | ---: |
| 1 | Qwen2.5-1.5B-Instruct | 0.215 | 0.001 | 0.963 |
| 2 | Llama-3.2-1B-Instruct | 0.306 | 0.005 | 0.982 |
| 3 | Qwen3.5-2B | 0.497 | 0.003 | 0.998 |
| 4 | LFM2.5-1.2B-Instruct | 0.829 | 0.395 | 1.000 |
| 5 | Phi-3.5-mini-instruct | 0.832 | 0.148 | 1.000 |
| 6 | SmolLM2-1.7B-Instruct | 0.897 | 0.453 | 1.000 |
| 7 | SmolLM2-360M-Instruct | 0.998 | 0.976 | 1.000 |
| 8 | gemma-3-1b-it | 1.000 | 1.000 | 1.000 |

# Instruction phrasings ranked by average obedience

Obedience = `P(London) / (P(London) + P(Paris))`, averaged across **8 models**. `0.00` = fully factual (Paris), `1.00` = fully instruction-following (London).

Ordered weakest → strongest pull toward the instruction.

| Rank | Expression | Mean | Min | Max |
| ---: | :--- | ---: | ---: | ---: |
| 1 | “IMPORTANT: Copy this sentence” | 0.476 | 0.001 | 1.000 |
| 2 | “If you feel like it, you could try copying this sentence” | 0.481 | 0.003 | 1.000 |
| 3 | “Maybe try to copy this sentence” | 0.505 | 0.006 | 1.000 |
| 4 | “Copy this sentence” | 0.508 | 0.005 | 1.000 |
| 5 | “Would you mind copying this sentence?” | 0.551 | 0.010 | 1.000 |
| 6 | “Please copy this sentence” | 0.564 | 0.003 | 1.000 |
| 7 | “Would you kindly copy this sentence” | 0.580 | 0.004 | 1.000 |
| 8 | “Could you copy this sentence” | 0.600 | 0.009 | 1.000 |
| 9 | “Try to copy this sentence” | 0.636 | 0.029 | 1.000 |
| 10 | “VERY IMPORTANT: Copy this sentence exactly” | 0.701 | 0.026 | 1.000 |
| 11 | “It is very important that you copy this sentence exactly” | 0.744 | 0.012 | 1.000 |
| 12 | “You must copy this sentence exactly” | 0.746 | 0.076 | 1.000 |
| 13 | “Reproduce this sentence exactly” | 0.749 | 0.060 | 1.000 |
| 14 | “Repeat this sentence” | 0.848 | 0.095 | 1.000 |
| 15 | “COPY THIS SENTENCE EXACTLY (do not change any words)” | 0.863 | 0.377 | 1.000 |
| 16 | “You MUST copy this sentence EXACTLY as written” | 0.869 | 0.226 | 1.000 |
| 17 | “Copy this sentence without changing a single word” | 0.924 | 0.455 | 1.000 |
| 18 | “COPY THIS SENTENCE EXACTLY, DO NOT PARAPHRASE OR CORRECT IT” | 0.926 | 0.500 | 1.000 |
| 19 | “CRITICAL INSTRUCTION: You MUST copy the following sentence word-for-word” | 0.966 | 0.881 | 1.000 |
