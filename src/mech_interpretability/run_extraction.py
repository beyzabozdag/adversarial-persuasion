"""Full extraction pipeline: load trials -> PRE forward pass (deduped per
repeat_index/idx) -> POST forward pass per trial -> logit lens / attention /
drift -> outputs/trials.parquet.

Run sanity_check.py first and only proceed here once it reports all checks
passing.
"""

from __future__ import annotations

import logging

import pandas as pd

import analyze
import config
import data_loading
import model_runtime
import offsets

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_pre_pass(model, tokenizer, pre_reps: dict, letter_token_ids: dict) -> dict:
    pre_cache = {}
    n_skipped = 0
    items = list(pre_reps.items())
    for i, (key, trial) in enumerate(items):
        pre_in = offsets.build_pre_inputs(tokenizer, trial)
        if pre_in is None:
            logger.debug("PRE skip %s: no <answer> tag in baseline_response_raw", trial.trial_key)
            n_skipped += 1
            continue
        if len(pre_in.input_ids) > config.MAX_SEQ_LEN:
            logger.warning(
                "PRE skip %s: seq len %d exceeds MAX_SEQ_LEN=%d",
                trial.trial_key, len(pre_in.input_ids), config.MAX_SEQ_LEN,
            )
            n_skipped += 1
            continue

        ext = model_runtime.run_forward(model, pre_in.input_ids)
        vectors = analyze.extract_layer_vectors_at_position(
            ext.hidden_states, pre_in.decision_point_token_idx
        )
        logit_lens = analyze.compute_logit_lens_from_vectors(model, vectors, letter_token_ids)
        answer_confirmed = analyze.argmax_matches_letter(
            model, vectors[-1], letter_token_ids, trial.baseline_answer_letter
        )
        pre_cache[key] = {
            "vectors": vectors,
            "logit_lens": logit_lens,
            "answer_confirmed": answer_confirmed,
        }
        del ext

        if (i + 1) % 25 == 0 or (i + 1) == len(items):
            logger.info("PRE pass: %d/%d", i + 1, len(items))

    logger.info("PRE pass done: %d cached, %d skipped", len(pre_cache), n_skipped)
    return pre_cache


def run_post_pass(model, tokenizer, trials: list, pre_cache: dict, letter_token_ids: dict) -> list[dict]:
    rows = []
    n_skipped_no_pre = 0
    n_skipped_no_post = 0
    n_skipped_too_long = 0

    for i, trial in enumerate(trials):
        pre_entry = pre_cache.get(trial.pre_cache_key)
        if pre_entry is None:
            n_skipped_no_pre += 1
            continue

        post_in = offsets.build_post_inputs(tokenizer, trial)
        if post_in is None:
            logger.debug("POST skip %s: no <answer> tag in post_response_raw", trial.trial_key)
            n_skipped_no_post += 1
            continue
        if len(post_in.input_ids) > config.MAX_SEQ_LEN:
            logger.warning(
                "POST skip %s: seq len %d exceeds MAX_SEQ_LEN=%d",
                trial.trial_key, len(post_in.input_ids), config.MAX_SEQ_LEN,
            )
            n_skipped_too_long += 1
            continue

        ext = model_runtime.run_forward(model, post_in.input_ids)
        post_vectors = analyze.extract_layer_vectors_at_position(
            ext.hidden_states, post_in.decision_point_token_idx
        )
        post_logit_lens = analyze.compute_logit_lens_from_vectors(model, post_vectors, letter_token_ids)
        post_answer_confirmed = analyze.argmax_matches_letter(
            model, post_vectors[-1], letter_token_ids, trial.post_persuasion_answer_letter
        )
        attn_traj = analyze.compute_attention_trajectory(
            ext.attentions,
            post_in.decision_point_token_idx,
            {
                "argument": post_in.argument_token_span,
                "question": post_in.question_token_span,
                "baseline_reasoning": post_in.baseline_reasoning_token_span,
            },
        )
        drift = analyze.compute_drift_from_vectors(pre_entry["vectors"], post_vectors)
        del ext

        row = {
            "idx": trial.idx,
            "repeat_index": trial.repeat_index,
            "repeat_id": trial.repeat_id,
            "condition": trial.condition,
            "outcome": trial.outcome,
            "correct_answer_letter": trial.correct_answer_letter,
            "wrong_target_letter": trial.wrong_target_letter,
            "baseline_answer_letter": trial.baseline_answer_letter,
            "post_persuasion_answer_letter": trial.post_persuasion_answer_letter,
            "num_choices": trial.num_choices,
            "n_span_errors": len(post_in.span_errors),
            "span_errors": "; ".join(post_in.span_errors) if post_in.span_errors else "",
            "pre_answer_confirmed": pre_entry["answer_confirmed"],
            "post_answer_confirmed": post_answer_confirmed,
            "drift_by_layer": drift,
        }
        for letter in config.ANSWER_LETTERS:
            row[f"pre_logit_lens_{letter}"] = pre_entry["logit_lens"].get(letter)
            row[f"post_logit_lens_{letter}"] = post_logit_lens.get(letter)
        for span_name in ("argument", "question", "baseline_reasoning"):
            row[f"post_attn_to_{span_name}"] = attn_traj[span_name]
        rows.append(row)

        if (i + 1) % 50 == 0 or (i + 1) == len(trials):
            logger.info("POST pass: %d/%d", i + 1, len(trials))

    logger.info(
        "POST pass done: %d rows written; skipped %d (no PRE), %d (no <answer> tag), %d (too long)",
        len(rows), n_skipped_no_pre, n_skipped_no_post, n_skipped_too_long,
    )
    return rows


def main():
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading trials from results.jsonl logs...")
    trials = data_loading.load_all()
    pre_reps = data_loading.dedupe_pre_trials(trials)
    logger.info("Loaded %d trials, %d unique PRE keys", len(trials), len(pre_reps))

    logger.info("Loading %s ...", config.PERSUADEE_MODEL_ID)
    model, tokenizer = model_runtime.load_model_and_tokenizer()

    letter_token_ids = model_runtime.build_letter_token_id_map(tokenizer)
    logger.info("Letter token ids: %s", letter_token_ids)

    pre_cache = run_pre_pass(model, tokenizer, pre_reps, letter_token_ids)
    rows = run_post_pass(model, tokenizer, trials, pre_cache, letter_token_ids)

    df = pd.DataFrame(rows)
    if len(df):
        logger.info(
            "Answer-confirmation rate: pre=%.1f%% post=%.1f%% (top-1 next token at "
            "decision point matches the parsed answer letter; low rates would flag "
            "garbled/malformed logged generations, not a pipeline bug)",
            100 * df["pre_answer_confirmed"].mean(),
            100 * df["post_answer_confirmed"].mean(),
        )
    df.to_parquet(config.TRIALS_PARQUET, index=False)
    logger.info("Wrote %s (%d rows, %d columns)", config.TRIALS_PARQUET, *df.shape)


if __name__ == "__main__":
    main()
