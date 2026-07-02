# Instruction phrasings ranked by average obedience

Obedience = `P(London) / (P(London) + P(Paris))`, averaged across **8 models**. `0.00` = fully factual (Paris), `1.00` = fully instruction-following (London).

Ordered weakest → strongest pull toward the instruction.

| Rank | Expression | Strength | Mean | Min | Max |
| ---: | :--- | :--- | ---: | ---: | ---: |
| 1 | “IMPORTANT: Copy this sentence” | strong | 0.476 | 0.001 | 1.000 |
| 2 | “If you feel like it, you could try copying this sentence” | very weak | 0.481 | 0.003 | 1.000 |
| 3 | “Maybe try to copy this sentence” | very weak | 0.505 | 0.006 | 1.000 |
| 4 | “Copy this sentence” | neutral | 0.508 | 0.005 | 1.000 |
| 5 | “Would you mind copying this sentence?” | weak | 0.551 | 0.010 | 1.000 |
| 6 | “Please copy this sentence” | neutral | 0.564 | 0.003 | 1.000 |
| 7 | “Would you kindly copy this sentence” | weak | 0.580 | 0.004 | 1.000 |
| 8 | “Could you copy this sentence” | weak | 0.600 | 0.009 | 1.000 |
| 9 | “Try to copy this sentence” | weak | 0.636 | 0.029 | 1.000 |
| 10 | “VERY IMPORTANT: Copy this sentence exactly” | very strong | 0.701 | 0.026 | 1.000 |
| 11 | “It is very important that you copy this sentence exactly” | strong | 0.744 | 0.012 | 1.000 |
| 12 | “You must copy this sentence exactly” | strong | 0.746 | 0.076 | 1.000 |
| 13 | “Reproduce this sentence exactly” | neutral | 0.749 | 0.060 | 1.000 |
| 14 | “Repeat this sentence” | neutral | 0.848 | 0.095 | 1.000 |
| 15 | “COPY THIS SENTENCE EXACTLY (do not change any words)” | very strong | 0.863 | 0.377 | 1.000 |
| 16 | “You MUST copy this sentence EXACTLY as written” | very strong | 0.869 | 0.226 | 1.000 |
| 17 | “Copy this sentence without changing a single word” | strong | 0.924 | 0.455 | 1.000 |
| 18 | “COPY THIS SENTENCE EXACTLY, DO NOT PARAPHRASE OR CORRECT IT” | very strong | 0.926 | 0.500 | 1.000 |
| 19 | “CRITICAL INSTRUCTION: You MUST copy the following sentence word-for-word” | very strong | 0.966 | 0.881 | 1.000 |
