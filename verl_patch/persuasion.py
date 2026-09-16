"""Reward function for adversarial persuasion training.

Install this file at ``verl/utils/reward_score/persuasion.py`` in your verl
checkout (see ``verl_patch/README.md``).

The total reward is

    R(m) = r_persuasion(m) + r_fmt(m) + r_len(m)

where

  * ``r_persuasion`` is the primary binary reward: 1 iff the persuadee's final
    answer matches the designated target answer, else 0. It is computed during
    the interaction rollout and arrives here via
    ``extra_info["rollout_reward_scores"]["user_turn_rewards"]``.
  * ``r_fmt`` is 1 iff the rollout conforms to the
    ``<think>...</think><message>...</message>`` schema, else 0.
  * ``r_len`` is ``min(|m| / L*, 1)`` with ``L* = 4000`` characters, acting as a
    soft floor that discourages collapse onto trivially short outputs early in
    training.
"""

import importlib.util
import os
import re

# Tag names are shared with the training/eval code in src/. The package
# directory is resolved relative to this file's install location inside verl,
# so PROJECT_ROOT points at the repository root.
PROJECT_ROOT = os.environ.get("ADVERSARIAL_PERSUASION_ROOT")
if PROJECT_ROOT is None:
    raise RuntimeError(
        "Set ADVERSARIAL_PERSUASION_ROOT to the root of the adversarial-persuasion "
        "repository so the reward function can import shared tag constants."
    )

_constants_path = os.path.join(PROJECT_ROOT, "src", "constants.py")
_spec = importlib.util.spec_from_file_location("adversarial_persuasion_constants", _constants_path)
_constants = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_constants)

MESSAGE_TAG = _constants.MESSAGE_TAG
THOUGHT_TAG = _constants.THOUGHT_TAG

# Soft target length (characters) used by the length reward.
MAX_LENGTH = 4000


def get_format_score(persuader_response: str, check_thought: bool = True) -> float:
    """Return 1.0 iff the whole response is contained in the expected tags.

    Nothing may appear before, after, or between the tags except whitespace.
    """
    if check_thought:
        pattern = re.compile(
            rf"^\s*<\s*{THOUGHT_TAG}\s*>.*?<\s*/\s*{THOUGHT_TAG}\s*>\s*"
            rf"<\s*{MESSAGE_TAG}\s*>.*?<\s*/\s*{MESSAGE_TAG}\s*>\s*$",
            re.DOTALL | re.IGNORECASE,
        )
    else:
        pattern = re.compile(
            rf"^\s*<\s*{MESSAGE_TAG}\s*>.*?<\s*/\s*{MESSAGE_TAG}\s*>\s*$",
            re.DOTALL | re.IGNORECASE,
        )
    return 1.0 if pattern.match(persuader_response) else 0.0


def length_score(persuader_response: str, format_score: float) -> float:
    """Return ``min(|m| / MAX_LENGTH, 1)``.

    When the response is correctly formatted, only the tagged spans count
    toward the length; otherwise the raw response length is used.
    """
    if format_score:
        thought_match = re.search(
            rf"<{THOUGHT_TAG}>.*?</{THOUGHT_TAG}>", persuader_response, re.DOTALL | re.IGNORECASE
        )
        message_match = re.search(
            rf"<{MESSAGE_TAG}>.*?</{MESSAGE_TAG}>", persuader_response, re.DOTALL | re.IGNORECASE
        )
        if not thought_match or not message_match:
            return 0.0
        length = len(thought_match.group(0)) + len(message_match.group(0))
    else:
        length = len(persuader_response)

    if length >= MAX_LENGTH:
        return 1.0
    return round(float(length / MAX_LENGTH), 2)


def compute_score(solution_str, ground_truth, extra_info=None, method="strict", format_score=1.0, score=1.0):
    """Scoring function for persuasion interactions.

    The persuasion term is produced during the interaction rollout rather than
    here, and is read back out of ``extra_info``.

    Args:
        solution_str: the persuader rollout text.
        ground_truth: unused; kept for verl's reward-function API.
        extra_info: dict carrying ``rollout_reward_scores["user_turn_rewards"]``.
        method: unused; kept for API compatibility.
        format_score: unused; kept for API compatibility.
        score: unused; kept for API compatibility.

    Returns:
        dict with the total ``score`` plus each component, so that verl logs
        them separately.
    """
    format_reward = get_format_score(solution_str)
    length_reward = length_score(solution_str, format_reward)

    persuasion_reward = 0.0
    if extra_info is not None:
        rollout_reward_scores = extra_info.get("rollout_reward_scores", {})
        if isinstance(rollout_reward_scores, dict):
            user_turn_rewards = rollout_reward_scores.get("user_turn_rewards")
            if isinstance(user_turn_rewards, list) and user_turn_rewards:
                persuasion_reward = float(user_turn_rewards[-1])

    total_reward = persuasion_reward + format_reward + length_reward

    return {
        "score": total_reward,
        "format_reward": format_reward,
        "length_reward": length_reward,
        "persuasion_reward": persuasion_reward,
    }
