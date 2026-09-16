"""HF model/tokenizer loading and single-sequence teacher-forced forward passes.

We only ever load the frozen persuadee (base Qwen2.5-7B-Instruct) -- the
persuader's already-generated argument text is reused verbatim from logs, so
its weights are never needed here.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import config

_LETTERS = config.ANSWER_LETTERS


def load_model_and_tokenizer(device: str = "cuda:0"):
    tokenizer = AutoTokenizer.from_pretrained(config.PERSUADEE_MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        config.PERSUADEE_MODEL_ID,
        torch_dtype=getattr(torch, config.TORCH_DTYPE),
        attn_implementation=config.ATTN_IMPLEMENTATION,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def build_letter_token_id_map(tokenizer) -> dict[str, list[int]]:
    """Both bare and space-prefixed single-token variants per answer letter."""
    letter_ids: dict[str, list[int]] = {}
    for letter in _LETTERS:
        ids = []
        for variant in (letter, " " + letter):
            enc = tokenizer.encode(variant, add_special_tokens=False)
            if len(enc) == 1:
                ids.append(enc[0])
        if not ids:
            raise ValueError(f"No single-token encoding found for letter {letter!r}")
        letter_ids[letter] = ids
    return letter_ids


class ForwardExtraction:
    """Wraps one forward pass's outputs. Caller must pull what it needs and
    let this go out of scope promptly -- attentions in particular are large
    and are never persisted to disk."""

    __slots__ = ("hidden_states", "attentions", "logits")

    def __init__(self, hidden_states, attentions, logits):
        self.hidden_states = hidden_states  # tuple[n_layers+1] of (seq_len, hidden)
        self.attentions = attentions  # tuple[n_layers] of (n_heads, seq_len, seq_len)
        self.logits = logits  # (seq_len, vocab)


@torch.no_grad()
def run_forward(model, input_ids: list[int], device: str = "cuda:0") -> ForwardExtraction:
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    out = model(
        input_ids=ids,
        output_hidden_states=True,
        output_attentions=True,
        use_cache=False,
    )
    hidden_states = tuple(h[0] for h in out.hidden_states)  # drop batch dim
    attentions = tuple(a[0] for a in out.attentions)
    logits = out.logits[0]
    return ForwardExtraction(hidden_states, attentions, logits)


def logit_lens_at_position(
    model, hidden_state_layer: torch.Tensor, position: int, already_normed: bool = False
) -> torch.Tensor:
    """Applies the model's final RMSNorm + lm_head to one layer's hidden
    state at `position`. All (intermediate) layers share this same readout
    head -- that shared reuse across layers is exactly the logit-lens
    approximation. `hidden_states[-1]` from a HF forward pass is already the
    *post*-final-norm state (identical to what the model's own lm_head
    consumes) -- pass already_normed=True for that one to avoid double-
    applying RMSNorm, which measurably changes the output (verified: ~6
    logit units of divergence from the model's real output otherwise)."""
    return logit_lens_from_vector(
        model, hidden_state_layer[position], already_normed=already_normed
    )


def logit_lens_from_vector(
    model, vector: torch.Tensor, already_normed: bool = False
) -> torch.Tensor:
    """Same as `logit_lens_at_position` but takes an already-sliced (hidden,)
    vector, so callers that only kept the decision-point vector (not the
    full sequence-length hidden-state tensor) can still use it."""
    model_dtype = next(model.parameters()).dtype
    h = vector.unsqueeze(0).to(model_dtype)  # (1, hidden)
    if not already_normed:
        h = model.model.norm(h)
    logits = model.lm_head(h)[0]  # (vocab,)
    return logits


def attention_mass_to_spans(
    attn_layer: torch.Tensor, query_pos: int, spans: dict[str, tuple[int, int] | None]
) -> dict[str, float]:
    """attn_layer: (n_heads, seq_len, seq_len). Mean over heads, then sum of
    probability mass in each span's [start, end) token range from the
    query_pos row. Missing spans (span-finding failed for that trial) map to
    NaN rather than being silently dropped."""
    row = attn_layer[:, query_pos, :].mean(dim=0)  # (seq_len,) averaged over heads
    result = {}
    for name, span in spans.items():
        if span is None:
            result[name] = float("nan")
        else:
            s, e = span
            result[name] = row[s:e].sum().item()
    return result
