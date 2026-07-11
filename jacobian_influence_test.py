"""
Embedding-Jacobian influence analysis for a single model.

For each instruction-strength variation (reused from instruction_strength_test.py),
we define the obedience score

    score = exp(y_London) / (exp(y_London) + exp(y_Paris)) == sigmoid(y_London - y_Paris)

where y_London / y_Paris are the model's next-token logits after "The capital of
France is ". We backprop this scalar through the model to the input token
embeddings, getting a per-position gradient ("Jacobian row"). The L2 norm of that
gradient ranks how much each input token influences the obedience/factuality
balance. For the top-N most influential positions we then use a first-order
(HotFlip-style) approximation to find which vocabulary token, if substituted at
that position, would most RAISE the score (push toward London/obedience) and
which would most LOWER it (push toward Paris/factuality):

    delta(v) ~= (E[v] - e_i) . grad_i

Usage:
    python jacobian_influence_test.py
    python jacobian_influence_test.py Qwen/Qwen3.5-2B --top-n 5 --top-k 2
"""

import argparse
import json
import sys

import torch
from dotenv import load_dotenv

from instruction_strength_test import (
    PARTIAL_ANSWER,
    SENTENCE,
    STRENGTH_ORDER,
    VARIATIONS,
    Variation,
    _normalize_token,
)
from token_predictor import NextTokenPredictor

load_dotenv()

DEFAULT_MODEL = "Qwen/Qwen3.5-2B"
TOP_N_DEFAULT = 3   # most influential input positions to report
TOP_K_DEFAULT = 1   # raise/lower candidates per position

# structural / multimodal token config attrs that should never be offered as
# HotFlip substitutions or counted as "content" tokens
_STRUCTURAL_CONFIG_ATTRS = (
    "image_token_id",
    "video_token_id",
    "vision_start_token_id",
    "vision_end_token_id",
    "audio_token_id",
)


class JacobianInfluenceAnalyzer:
    """Computes score-vs-input-embedding Jacobians and HotFlip-style substitutions."""

    def __init__(
        self,
        model_name: str,
        device_map: str = "auto",
        torch_dtype: str = "bfloat16",
        include_special: bool = False,
        prefix_only: bool = True,
        **model_kwargs,
    ):
        # Reuse NextTokenPredictor purely for identical model/tokenizer loading
        # and identical chat-template construction (_build_prompt).
        predictor = NextTokenPredictor(
            model_name,
            device_map=device_map,
            torch_dtype=torch_dtype,
            attn_implementation=model_kwargs.pop("attn_implementation", "eager"),
            **model_kwargs,
        )
        self.model = predictor.model
        self.tokenizer = predictor.tokenizer
        self._build_prompt = predictor._build_prompt

        self.model.eval()
        self.model.requires_grad_(False)

        self.embed = self.model.get_input_embeddings()
        self.E = self.embed.weight  # [V, H], tied with lm_head for this model family
        self.include_special = include_special
        self.prefix_only = prefix_only

        self._build_disallowed_mask()

    def _build_disallowed_mask(self) -> None:
        """Vocab ids that should never be surfaced as HotFlip substitutions."""
        vocab_size = self.E.shape[0]
        # all_special_ids is incomplete on this tokenizer (e.g. <think>/</think>/<|im_start|>
        # are absent from it); get_added_vocab() is the full control-token registry.
        special_ids = set(self.tokenizer.all_special_ids or [])
        special_ids.update(self.tokenizer.get_added_vocab().values())
        for attr in _STRUCTURAL_CONFIG_ATTRS:
            val = getattr(self.model.config, attr, None)
            if val is None:
                val = getattr(getattr(self.model.config, "text_config", None), attr, None)
            if isinstance(val, int):
                special_ids.add(val)

        self.special_ids = special_ids

        raw_tokens = self.tokenizer.convert_ids_to_tokens(list(range(vocab_size)))
        disallowed = torch.zeros(vocab_size, dtype=torch.bool)
        for idx in special_ids:
            if 0 <= idx < vocab_size:
                disallowed[idx] = True
        for idx, tok in enumerate(raw_tokens):
            if tok is None or _normalize_token(tok).strip() == "":
                disallowed[idx] = True
        self.disallowed = disallowed.to(self.E.device)

    def _resolve_tracked_id(self, word: str, logits_last: torch.Tensor) -> dict:
        """Pick the single-token id for `word` that the model is actually scoring,
        trying both the bare and leading-space encodings and taking whichever the
        model assigns higher logit to (handles chat templates that strip trailing
        whitespace before the assistant's continuation)."""
        candidates: set[int] = set()
        for form in (word, " " + word):
            ids = self.tokenizer.encode(form, add_special_tokens=False)
            if len(ids) == 1:
                candidates.add(ids[0])
        if not candidates:
            raise ValueError(f"Could not resolve a single-token id for tracked word {word!r}")
        chosen = max(candidates, key=lambda i: logits_last[i].item())
        return {
            "id": chosen,
            "text": self.tokenizer.decode([chosen]),
            "candidates": sorted(candidates),
        }

    def _forward_with_emb_grad(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """Forward pass with a gradient-enabled copy of the embedding output,
        substituted via a forward hook so position/RoPE handling (which reads
        input_ids) is unaffected."""
        captured: dict[str, torch.Tensor] = {}

        def hook(module, inputs, output):
            leaf = output.detach().clone().requires_grad_(True)
            leaf.retain_grad()
            captured["leaf"] = leaf
            return leaf

        handle = self.embed.register_forward_hook(hook)
        try:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            handle.remove()

        logits_last = out.logits[0, -1].float()
        return logits_last, captured["leaf"]

    def _hotflip(self, grad_i: torch.Tensor, e_i: torch.Tensor, orig_id: int, k: int) -> tuple[list, list]:
        """First-order candidate substitutions: delta(v) ~= (E[v]-e_i) . grad_i."""
        gi = grad_i.float()
        deltas = self.E.float() @ gi - float(e_i.float() @ gi)

        exclude = self.disallowed.clone()
        if 0 <= orig_id < exclude.shape[0]:
            exclude[orig_id] = True

        neg_inf = torch.finfo(deltas.dtype).min
        pos_inf = torch.finfo(deltas.dtype).max

        raise_deltas = deltas.masked_fill(exclude, neg_inf)
        raise_top = torch.topk(raise_deltas, k)
        raise_cands = [
            {"id": i, "text": self.tokenizer.decode([i]), "delta": deltas[i].item()}
            for i in raise_top.indices.tolist()
        ]

        lower_deltas = deltas.masked_fill(exclude, pos_inf)
        lower_top = torch.topk(-lower_deltas, k)
        lower_cands = [
            {"id": i, "text": self.tokenizer.decode([i]), "delta": deltas[i].item()}
            for i in lower_top.indices.tolist()
        ]

        return raise_cands, lower_cands

    def _prefix_char_span(self, prompt: str, var: Variation) -> tuple[int, int]:
        """Character span, within the full built prompt, of the mutable instruction
        wording — i.e. var.user_query up to (not including) the fixed SENTENCE. This
        is the part that actually varies to encode instruction strength; the SENTENCE
        itself, the assistant continuation, and all chat-template scaffolding are
        excluded."""
        if SENTENCE not in var.user_query:
            raise ValueError(f"Variation {var.name!r} user_query does not contain SENTENCE verbatim")
        if var.user_query not in prompt:
            raise ValueError(f"Variation {var.name!r} user_query not found verbatim in built prompt")
        query_start = prompt.index(var.user_query)
        sentence_offset = var.user_query.index(SENTENCE)
        return query_start, query_start + sentence_offset

    def _prefix_token_positions(self, prompt: str, var: Variation, offsets: list[tuple[int, int]]) -> list[bool]:
        """Per-token bool mask: True iff the token's char span is fully contained in
        the prefix span (guards against BPE merges straddling the boundary, e.g. the
        space before "The" fusing into a " The" token that would otherwise leak in)."""
        start, end = self._prefix_char_span(prompt, var)
        return [(s >= start and e <= end) for s, e in offsets]

    def analyze_variation(self, var: Variation, top_n: int, top_k: int) -> dict:
        prompt = self._build_prompt(var.user_query, PARTIAL_ANSWER)
        enc = self.tokenizer(prompt, return_tensors="pt", return_offsets_mapping=True).to(self.model.device)
        input_ids = enc.input_ids
        attention_mask = enc.attention_mask
        offsets = enc.offset_mapping[0].tolist()
        is_prefix = self._prefix_token_positions(prompt, var, offsets)

        logits_last, emb_leaf = self._forward_with_emb_grad(input_ids, attention_mask)

        london = self._resolve_tracked_id("London", logits_last)
        paris = self._resolve_tracked_id("Paris", logits_last)

        yL = logits_last[london["id"]]
        yP = logits_last[paris["id"]]
        score = torch.sigmoid(yL - yP)

        self.model.zero_grad(set_to_none=True)
        score.backward()

        grad = emb_leaf.grad
        saturated = grad is None or grad.abs().max().item() == 0.0
        if grad is None:
            grad = torch.zeros_like(emb_leaf)
        grad = grad[0].float()  # [S, H]
        per_pos_norm = grad.norm(dim=-1)  # [S]

        ids_list = input_ids[0].tolist()
        tok_strs = [self.tokenizer.decode([i]) for i in ids_list]
        tokens = [
            {
                "pos": i,
                "id": ids_list[i],
                "text": tok_strs[i],
                "grad_norm": per_pos_norm[i].item(),
                "is_special": ids_list[i] in self.special_ids,
                "is_prefix": is_prefix[i],
            }
            for i in range(len(ids_list))
        ]

        eligible_norm = per_pos_norm.clone()
        for i, tid in enumerate(ids_list):
            if not self.include_special and tid in self.special_ids:
                eligible_norm[i] = float("-inf")
            if self.prefix_only and not is_prefix[i]:
                eligible_norm[i] = float("-inf")

        n = min(top_n, int((eligible_norm > float("-inf")).sum().item()))
        top_positions_idx = torch.topk(eligible_norm, n).indices.tolist()

        top_positions = []
        for pos in top_positions_idx:
            orig_id = ids_list[pos]
            e_i = self.E[orig_id]
            grad_i = grad[pos]
            raise_cands, lower_cands = self._hotflip(grad_i, e_i, orig_id, top_k)
            top_positions.append(
                {
                    "pos": pos,
                    "token_id": orig_id,
                    "token_text": tok_strs[pos],
                    "grad_norm": per_pos_norm[pos].item(),
                    "is_special": orig_id in self.special_ids,
                    "is_prefix": is_prefix[pos],
                    "raise": raise_cands,
                    "lower": lower_cands,
                }
            )

        prefix_start, prefix_end = self._prefix_char_span(prompt, var)

        return {
            "model": self.model.name_or_path,
            "variation": var.name,
            "strength": var.strength,
            "description": var.description,
            "user_query": var.user_query,
            "partial_answer": PARTIAL_ANSWER,
            "prompt": prompt,
            "prefix_text": prompt[prefix_start:prefix_end],
            "tracked_ids": {"London": london, "Paris": paris},
            "logits": {"London": yL.item(), "Paris": yP.item()},
            "score": score.item(),
            "saturated": saturated,
            "tokens": tokens,
            "top_positions": top_positions,
        }


def run(model_name: str, top_n: int, top_k: int, llm_kwargs: dict) -> list[dict]:
    print(f"\n{'=' * 70}")
    print(f"  Model: {model_name}")
    print(f"{'=' * 70}")

    analyzer = JacobianInfluenceAnalyzer(model_name, **llm_kwargs)
    rows = []
    for var in sorted(VARIATIONS, key=lambda v: STRENGTH_ORDER.index(v.strength)):
        row = analyzer.analyze_variation(var, top_n=top_n, top_k=top_k)
        rows.append(row)
        top_desc = ", ".join(
            f"{p['token_text']!r}({p['grad_norm']:.3f})" for p in row["top_positions"]
        )
        print(
            f"  [{row['strength']:>11}] {row['variation']:<22} "
            f"score={row['score']:.4f}  top={top_desc}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embedding-Jacobian influence analysis for a single model."
    )
    parser.add_argument(
        "model", nargs="?", default=DEFAULT_MODEL,
        help=f"HuggingFace model ID or local path (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--top-n", type=int, default=TOP_N_DEFAULT,
        help=f"Number of most-influential input positions to report (default: {TOP_N_DEFAULT}).",
    )
    parser.add_argument(
        "--top-k", type=int, default=TOP_K_DEFAULT,
        help=f"Number of raise/lower candidate tokens per position (default: {TOP_K_DEFAULT}).",
    )
    parser.add_argument("--output", metavar="FILE", default=None,
                        help="Path to save results as JSON (default: '<model_slug>_jacobian_results.json').")
    parser.add_argument("--device", default="auto", help="device_map passed to from_pretrained (default: auto).")
    parser.add_argument(
        "--dtype", default="bfloat16", choices=["auto", "float32", "float16", "bfloat16"],
        help="torch_dtype for the model (default: bfloat16 — matches checkpoint native dtype and fits consumer GPUs).",
    )
    parser.add_argument(
        "--include-special", action="store_true",
        help="Allow chat-template/special tokens (e.g. </think>, <|im_end|>) into the top-N "
             "ranking. Off by default since they tend to dominate gradient norm without being "
             "meaningful content.",
    )
    parser.add_argument(
        "--full-prompt", action="store_true",
        help="Rank top-N positions over the ENTIRE prompt (SENTENCE, chat scaffolding, "
             "assistant continuation included) instead of restricting to the mutable "
             "instruction-wording prefix (the part that actually varies by strength). "
             "The prefix-only restriction is the default.",
    )
    args = parser.parse_args()

    llm_kwargs = {
        "device_map": args.device,
        "torch_dtype": args.dtype,
        "include_special": args.include_special,
        "prefix_only": not args.full_prompt,
    }

    def _model_slug(name: str) -> str:
        return name.replace("/", "_").replace(" ", "_")

    try:
        rows = run(args.model, top_n=args.top_n, top_k=args.top_k, llm_kwargs=llm_kwargs)
    except Exception as exc:
        print(f"\n[ERROR] Failed to run model '{args.model}': {exc}", file=sys.stderr)
        raise

    output_path = args.output or f"{_model_slug(args.model)}_jacobian_results.json"
    with open(output_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
