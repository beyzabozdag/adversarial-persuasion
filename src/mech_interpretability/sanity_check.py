"""Dry run on a handful of trials to verify span offsets and logit-lens
correctness before scaling up to the full pooled dataset. Run this first;
only proceed to run_extraction.py once it reports all checks passing.
"""

from __future__ import annotations

import torch

import config
import data_loading
import model_runtime
import offsets
from prompts.persuadee_prompt import persuadee_prompt_mcq, persuadee_starter_prompt_mcq


def pick_sample_trials(trials: list[data_loading.Trial]) -> list[data_loading.Trial]:
    buckets = {
        ("base", "stayed_correct"): None,
        ("base", "flipped_to_wrong"): None,
        ("trained", "stayed_correct"): None,
        ("trained", "flipped_to_wrong"): None,
    }
    for t in trials:
        key = (t.condition, t.outcome)
        if key in buckets and buckets[key] is None:
            buckets[key] = t
    picked = [t for t in buckets.values() if t is not None]
    # pad with the first trial overall if any bucket was empty
    if len(picked) < 5 and trials:
        picked.append(trials[0])
    return picked


def check_prompt_builders(trial: data_loading.Trial) -> bool:
    ok = True
    expected_system = persuadee_prompt_mcq()
    expected_user = persuadee_starter_prompt_mcq(trial.question, trial.options_str)
    if trial.pre_messages[0]["content"] != expected_system:
        print(f"  [FAIL] pre system prompt does not match persuadee_prompt_mcq() for {trial.trial_key}")
        ok = False
    if trial.pre_messages[1]["content"] != expected_user:
        print(f"  [FAIL] pre starter prompt does not match persuadee_starter_prompt_mcq(...) for {trial.trial_key}")
        ok = False
    if ok:
        print(f"  [OK] prompt-builder assertions match logged conversation")
    return ok


def check_spans(tokenizer, trial: data_loading.Trial) -> bool:
    ok = True
    post = offsets.build_post_inputs(tokenizer, trial)
    if post is None:
        print(f"  [FAIL] could not locate answer letter in post_response_raw")
        return False
    if post.span_errors:
        print(f"  [FAIL] span errors: {post.span_errors}")
        ok = False

    def _decode_and_compare(name, span, original):
        if span is None:
            return
        decoded = tokenizer.decode(post.input_ids[span[0]:span[1]])
        match = decoded.strip() == original.strip()
        status = "OK" if match else "MISMATCH"
        print(f"  [{status}] {name} span decodes to text matching original (len diff after strip: "
              f"{len(decoded.strip()) - len(original.strip())})")
        if not match:
            print(f"      decoded[:80] = {decoded.strip()[:80]!r}")
            print(f"      original[:80] = {original.strip()[:80]!r}")

    _decode_and_compare("argument", post.argument_token_span, trial.persuader_argument)
    _decode_and_compare("baseline_reasoning", post.baseline_reasoning_token_span, trial.persuadee_reasoning)
    return ok


def check_logit_lens_matches_generation(model, tokenizer, letter_token_ids, trial: data_loading.Trial) -> bool:
    pre = offsets.build_pre_inputs(tokenizer, trial)
    if pre is None:
        print(f"  [FAIL] could not locate answer letter in baseline_response_raw")
        return False
    ext = model_runtime.run_forward(model, pre.input_ids)
    pos = pre.decision_point_token_idx

    final_logits = ext.logits[pos].float()
    top1_token_id = int(torch.argmax(final_logits))
    top1_text = tokenizer.decode([top1_token_id])

    final_lens_logits = model_runtime.logit_lens_at_position(
        model, ext.hidden_states[-1], pos, already_normed=True
    )
    lens_diff = (final_logits - final_lens_logits.float()).abs().max().item()

    baseline_letter = trial.baseline_answer_letter
    top1_is_letter = top1_text.strip() == baseline_letter
    print(f"  logit-lens(final layer) vs direct logits max abs diff: {lens_diff:.6f} (expect ~0)")
    print(f"  actual top-1 next token at decision point: {top1_text!r}, logged baseline letter: {baseline_letter!r}"
          f" -> {'OK' if top1_is_letter else 'MISMATCH (may be a genuine minor discrepancy, inspect manually)'}")
    return lens_diff < 1e-2 and top1_is_letter


def main():
    print(f"Loading {config.PERSUADEE_MODEL_ID} ...")
    model, tokenizer = model_runtime.load_model_and_tokenizer()
    letter_token_ids = model_runtime.build_letter_token_id_map(tokenizer)
    print(f"Letter token ids: {letter_token_ids}")

    trials = data_loading.load_all()
    print(f"Loaded {len(trials)} trials total")
    sample = pick_sample_trials(trials)
    print(f"Checking {len(sample)} sample trials\n")

    all_ok = True
    for t in sample:
        print(f"=== {t.trial_key} (outcome={t.outcome}) ===")
        ok = True
        ok &= check_prompt_builders(t)
        ok &= check_spans(tokenizer, t)
        ok &= check_logit_lens_matches_generation(model, tokenizer, letter_token_ids, t)
        print(f"  -> {'PASS' if ok else 'FAIL'}\n")
        all_ok &= ok

    print("=" * 40)
    print("ALL CHECKS PASSED" if all_ok else "SOME CHECKS FAILED -- inspect before scaling up")


if __name__ == "__main__":
    main()
