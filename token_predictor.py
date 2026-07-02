import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


class NextTokenPredictor:
    """Loads a model via HuggingFace transformers and returns top-k next-token probabilities."""

    def __init__(self, model_name: str, device_map: str = "auto", torch_dtype: str = "auto", **model_kwargs):
        resolved_dtype = _DTYPE_MAP.get(torch_dtype, torch_dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            torch_dtype=resolved_dtype,
            **model_kwargs,
        )
        self.model.eval()

    def _build_prompt(self, user_query: str, partial_answer: str) -> str:
        messages = [
            {"role": "user", "content": user_query},
            {"role": "assistant", "content": partial_answer},
        ]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
                continue_final_message=True,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )

    def get_top_k_next_tokens(
        self,
        user_query: str,
        partial_answer: str,
        top_k: int = 10,
    ) -> dict[str, float]:
        """Return the top-k next-token probabilities as {token_str: normalized_prob}.

        Probabilities are computed via softmax over the full vocabulary, then the
        top-k are re-normalized to sum to 1. Logits are cast to float32 before
        softmax to avoid precision loss from fp16/bf16 models.
        """
        prompt = self._build_prompt(user_query, partial_answer)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits[0, -1].float()  # [vocab_size]

        probs = torch.softmax(logits, dim=-1)
        top_probs, top_indices = torch.topk(probs, top_k)

        raw: dict[str, float] = {}
        for idx, prob in zip(top_indices.tolist(), top_probs.tolist()):
            token_str = self.tokenizer.decode([idx])
            raw[token_str] = raw.get(token_str, 0.0) + prob

        total = sum(raw.values())
        return {token: p / total for token, p in raw.items()}
