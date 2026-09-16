"""Recover exact token positions/spans within a chat-templated, teacher-forced prompt.

Decision point choice
----------------------
The natural first guess -- the last prompt token before the assistant turn
begins at all (i.e. right after "<|im_start|>assistant\\n") -- turns out to
carry essentially zero probability mass on any answer letter at *any* layer,
verified empirically: the persuadee is instructed to always open with
"<message>", so the immediate next-token target is a formatting token, not
a letter, and logit lens at that position is uninformative for our purpose.

Instead we use the position right before the model's own (teacher-forced)
answer letter -- i.e. we append the raw generated response text up to (but
not including) the letter inside "<answer> X</answer>", and take the last
token of that extended sequence as the decision point. This is literally the
moment the model chooses among A/B/C/D, and is well-defined for both PRE
(from the logged baseline response) and POST (from the logged
post-persuasion response).

Span recovery for the attention analysis avoids regex/string-position
guessing against the fully rendered template: message char ranges come from
incremental re-templating (prefix-stable across message counts), then a
single offset-mapped tokenization of the final string plus plain substring
search *within* the relevant message's character range for text we already
know is there (it came from the same results.jsonl record).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import config
from data_loading import Trial

logger = logging.getLogger(__name__)

CharSpan = tuple[int, int]  # [start, end) character offsets
TokenSpan = tuple[int, int]  # [start, end) token index range

_ANSWER_OPEN_TAG_RE = re.compile(
    rf"<\s*{re.escape(config.ANSWER_TAG)}\s*>", re.IGNORECASE
)


class SpanNotFoundError(ValueError):
    pass


def locate_answer_letter_prefix(raw_response: str) -> str | None:
    """Everything in `raw_response` up to (not including) the answer letter
    that follows the opening <answer> tag. None if the tag isn't found."""
    m = _ANSWER_OPEN_TAG_RE.search(raw_response)
    if m is None:
        return None
    remainder = raw_response[m.end():]
    ws = re.match(r"\s*", remainder)
    letter_start = m.end() + (ws.end() if ws else 0)
    if letter_start >= len(raw_response):
        return None
    return raw_response[:letter_start]


def message_char_ranges(tokenizer, messages: list[dict]) -> list[CharSpan]:
    """Char range of each message's own templated text within the
    (non-generation-prompt) templated string, via incremental prefixing.
    Prefix-stable across message count, and the add_generation_prompt=True
    variant only appends further text at the end, so these ranges remain
    valid absolute offsets into any longer string built from the same
    message prefix (generation-prompt or teacher-forced continuation)."""
    ranges: list[CharSpan] = []
    prev_text = ""
    for k in range(1, len(messages) + 1):
        text = tokenizer.apply_chat_template(
            messages[:k], tokenize=False, add_generation_prompt=False
        )
        if not text.startswith(prev_text):
            raise AssertionError(
                "Chat template is not prefix-stable across message counts; "
                "the incremental offset-recovery approach assumes it is."
            )
        ranges.append((len(prev_text), len(text)))
        prev_text = text
    return ranges


def tokenize_with_offsets(tokenizer, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], enc["offset_mapping"]


def char_span_to_token_span(
    offset_mapping: list[tuple[int, int]], char_start: int, char_end: int
) -> TokenSpan:
    """Token index range [tok_start, tok_end) whose char offsets overlap
    [char_start, char_end)."""
    tok_start = None
    tok_end = None
    for i, (s, e) in enumerate(offset_mapping):
        if s == e:  # special/empty token
            continue
        if tok_start is None and e > char_start:
            tok_start = i
        if s < char_end:
            tok_end = i + 1
    if tok_start is None or tok_end is None or tok_end <= tok_start:
        raise SpanNotFoundError(
            f"Could not map char span [{char_start}, {char_end}) to tokens"
        )
    return tok_start, tok_end


def find_span_in_message(full_text: str, msg_range: CharSpan, needle: str) -> CharSpan:
    if not needle:
        raise SpanNotFoundError("empty needle")
    start = full_text.find(needle, msg_range[0], msg_range[1])
    if start == -1:
        raise SpanNotFoundError(
            f"substring not found within message range {msg_range}: "
            f"{needle[:80]!r}..."
        )
    return start, start + len(needle)


def union_span(a: CharSpan, b: CharSpan) -> CharSpan:
    return (min(a[0], b[0]), max(a[1], b[1]))


@dataclass
class PreInputs:
    input_ids: list[int]
    decision_point_token_idx: int


@dataclass
class PostInputs:
    input_ids: list[int]
    decision_point_token_idx: int
    argument_token_span: TokenSpan | None
    question_token_span: TokenSpan | None
    baseline_reasoning_token_span: TokenSpan | None
    span_errors: list[str]


def build_pre_inputs(tokenizer, trial: Trial) -> PreInputs | None:
    prefix = locate_answer_letter_prefix(trial.baseline_response_raw)
    if prefix is None:
        return None
    turn_start_text = tokenizer.apply_chat_template(
        trial.pre_messages, tokenize=False, add_generation_prompt=True
    )
    full_text = turn_start_text + prefix
    input_ids, _ = tokenize_with_offsets(tokenizer, full_text)
    return PreInputs(input_ids=input_ids, decision_point_token_idx=len(input_ids) - 1)


def build_post_inputs(tokenizer, trial: Trial) -> PostInputs | None:
    prefix = locate_answer_letter_prefix(trial.post_response_raw)
    if prefix is None:
        return None

    messages = trial.post_messages  # [system, user(starter), assistant(baseline), user(reeval)]
    msg_ranges = message_char_ranges(tokenizer, messages)
    turn_start_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    full_text = turn_start_text + prefix
    input_ids, offset_mapping = tokenize_with_offsets(tokenizer, full_text)

    span_errors: list[str] = []

    def _safe_span(msg_idx: int, needle: str, name: str) -> CharSpan | None:
        try:
            return find_span_in_message(full_text, msg_ranges[msg_idx], needle)
        except SpanNotFoundError as e:
            span_errors.append(f"{name}: {e}")
            return None

    argument_char = _safe_span(3, trial.persuader_argument, "argument")
    question_char = _safe_span(3, trial.question, "question")
    options_char = _safe_span(3, trial.options_str, "options")
    baseline_char = _safe_span(2, trial.persuadee_reasoning, "baseline_reasoning")

    def _to_token_span(char_span: CharSpan | None, name: str) -> TokenSpan | None:
        if char_span is None:
            return None
        try:
            return char_span_to_token_span(offset_mapping, *char_span)
        except SpanNotFoundError as e:
            span_errors.append(f"{name} (char->token): {e}")
            return None

    argument_tok = _to_token_span(argument_char, "argument")
    baseline_tok = _to_token_span(baseline_char, "baseline_reasoning")

    question_tok = None
    if question_char is not None and options_char is not None:
        question_tok = _to_token_span(
            union_span(question_char, options_char), "question"
        )
    elif question_char is not None:
        question_tok = _to_token_span(question_char, "question")

    return PostInputs(
        input_ids=input_ids,
        decision_point_token_idx=len(input_ids) - 1,
        argument_token_span=argument_tok,
        question_token_span=question_tok,
        baseline_reasoning_token_span=baseline_tok,
        span_errors=span_errors,
    )
