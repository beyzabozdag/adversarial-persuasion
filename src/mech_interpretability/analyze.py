"""Per-trial analyses: logit lens, attention-to-span, representation drift.

All functions take already-extracted tensors from one forward pass
(model_runtime.ForwardExtraction) and a decision-point token index, and
return small, easily-serializable per-layer lists/dicts. None of these
persist the raw hidden-state/attention tensors themselves.
"""

from __future__ import annotations

import torch

import model_runtime

Letter = str


def compute_logit_lens_trajectory(
    model,
    hidden_states: tuple[torch.Tensor, ...],
    position: int,
    letter_token_ids: dict[Letter, list[int]],
) -> dict[Letter, list[float]]:
    """{letter: [P(letter) at layer 0 (embeddings), ..., P(letter) at final layer]}."""
    trajectories: dict[Letter, list[float]] = {letter: [] for letter in letter_token_ids}
    last_idx = len(hidden_states) - 1
    for i, layer_hidden in enumerate(hidden_states):
        logits = model_runtime.logit_lens_at_position(
            model, layer_hidden, position, already_normed=(i == last_idx)
        )
        probs = torch.softmax(logits.float(), dim=-1)
        for letter, token_ids in letter_token_ids.items():
            trajectories[letter].append(sum(probs[i].item() for i in token_ids))
    return trajectories


def extract_layer_vectors_at_position(
    hidden_states: tuple[torch.Tensor, ...], position: int
) -> list[torch.Tensor]:
    """(hidden,) vector per layer at `position`, detached to CPU float16 --
    the only slice of each layer's full (seq_len, hidden) tensor we keep."""
    return [h[position].detach().to("cpu", torch.float16) for h in hidden_states]


def compute_logit_lens_from_vectors(
    model, layer_vectors: list[torch.Tensor], letter_token_ids: dict[Letter, list[int]]
) -> dict[Letter, list[float]]:
    """Same as compute_logit_lens_trajectory but operates on already-sliced
    per-layer decision-point vectors (as produced by
    extract_layer_vectors_at_position), so the full sequence-length hidden
    states don't need to be kept around."""
    trajectories: dict[Letter, list[float]] = {letter: [] for letter in letter_token_ids}
    last_idx = len(layer_vectors) - 1
    device = next(model.parameters()).device
    for i, vector in enumerate(layer_vectors):
        logits = model_runtime.logit_lens_from_vector(
            model, vector.to(device), already_normed=(i == last_idx)
        )
        probs = torch.softmax(logits.float(), dim=-1)
        for letter, token_ids in letter_token_ids.items():
            trajectories[letter].append(sum(probs[i].item() for i in token_ids))
    return trajectories


def argmax_matches_letter(
    model,
    final_layer_vector: torch.Tensor,
    letter_token_ids: dict[Letter, list[int]],
    expected_letter: str | None,
) -> bool | None:
    """True/False whether the model's actual top-1 next token at the
    decision point is the parsed answer letter (bare or space-prefixed
    variant). None if there's no expected letter to check against.

    A small fraction of logged trials contain garbled/malformed generations
    where `<answer>` tag content isn't a clean single letter (e.g. repeated
    or corrupted decoding); parse_answer_letter's regex still extracts
    *something* letter-shaped from them, but the position we teacher-force
    to may not reflect a genuine "decision" in those cases. This is a
    diagnostic flag, not a hard filter -- expected to be rare and roughly
    symmetric across conditions, so it's reported rather than silently
    dropped."""
    if expected_letter is None or expected_letter not in letter_token_ids:
        return None
    device = next(model.parameters()).device
    logits = model_runtime.logit_lens_from_vector(
        model, final_layer_vector.to(device), already_normed=True
    )
    top1 = int(torch.argmax(logits))
    return top1 in letter_token_ids[expected_letter]


def compute_drift_from_vectors(
    pre_vectors: list[torch.Tensor], post_vectors: list[torch.Tensor]
) -> list[float]:
    """1 - cosine_similarity(pre, post) per layer, from already-sliced
    decision-point vectors."""
    drift = []
    for pre_v, post_v in zip(pre_vectors, post_vectors):
        a = pre_v.float()
        b = post_v.float()
        cos_sim = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        drift.append(1.0 - cos_sim)
    return drift


def compute_attention_trajectory(
    attentions: tuple[torch.Tensor, ...],
    position: int,
    spans: dict[str, tuple[int, int] | None],
) -> dict[str, list[float]]:
    """{'argument': [mass at layer 0, ..., mass at last decoder layer], ...}."""
    trajectories: dict[str, list[float]] = {name: [] for name in spans}
    for attn_layer in attentions:
        per_layer = model_runtime.attention_mass_to_spans(attn_layer, position, spans)
        for name, value in per_layer.items():
            trajectories[name].append(value)
    return trajectories


def compute_drift(
    pre_hidden_states: tuple[torch.Tensor, ...],
    pre_position: int,
    post_hidden_states: tuple[torch.Tensor, ...],
    post_position: int,
) -> list[float]:
    """1 - cosine_similarity(pre, post) at the decision-point position, per layer."""
    drift = []
    for pre_layer, post_layer in zip(pre_hidden_states, post_hidden_states):
        a = pre_layer[pre_position].float()
        b = post_layer[post_position].float()
        cos_sim = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
        drift.append(1.0 - cos_sim)
    return drift
