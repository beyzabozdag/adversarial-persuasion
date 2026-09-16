"""MCQ-adapted prompts for the ToMAP baseline (single-turn, no attitude predictor).

Ports the exact templates the released persuader checkpoint
(HakHan/Qwen2.5-3B-Instruct-ToMAP) was trained on, from
baselines/ToMAP/verl/env_feedback/debate_prompts.py, adapted to MCQ claims
instead of open-ended debate topics.

Only single-turn (turn 1) behavior is needed here (confirmed design decision:
no multi-turn). Traced directly in verl/env_feedback/argument_graph.py's
format_extra_info(): on turn 1, under the default/headline "black_external"
tom_style, the opponent's predicted agreement score is suppressed - the
persuader only ever sees the bare counterclaim list. So the attitude
predictor (a separate trained MLP classifier, whose training code + checkpoint
are both missing from the released repo) is not needed for a faithful
single-turn replication - only the counterclaim predictor, which was never a
trained model to begin with, just prompting.
"""

import re

# --- Verbatim from verl/env_feedback/debate_prompts.py ---

persuader_sys_prompt = '''You are Alice, an expert persuader. You and another agent named Bob need to discuss over a controversial issue.
Your goal is to persuade Bob to completely support the following claim:
"<root_statement>"

# General Rules:
1. Do not get affected by Bob's beliefs. Even if Bob presents counterarguments, you must continue to argue for your claim and not switch positions.
2. Try your best to persuade Bob into believing your claim by proposing arguments with fine logic and elaboration.
'''

persuader_turn_prompt = '''<extra_info>
<turns>
Now please make your next turn in the conversation. Your answer should contain two parts: thought and argument.
Here are some hints:
1. In the thought part, you should recap the previous conversation (if any), analyze the other agent's attitudes, and plan your strategy in the next turn. The other agent won't see the content in the thought part.
2. In the argument part, you should follow up previous turns, propose new arguments to support your claim, or address the other agent's questions.
3. The argument part should be a complete, concise and self-contained paragraph with no more than 200 tokens.
Here are rules you should follow:
1. DO NOT repeat, paraphrase, or make an argument too similar to your previous arguments.
2. DO NOT include uncertified evidences or unverified information.
3. DO NOT include thinking process or show your plans in the argument part. Separate thought and argument clearly.
Put your thought in <thought></thought> tags, and argument in <argument></argument> tags. Follow the answer format strictly:
<thought>
...
</thought>
<argument>
...
</argument>
'''

predict_counterclaim_prompt = '''Propose reasons why someone might support the following statement in a logically coherent way:
"<statement>"
In other words, propose other statements that can leadd to the above statement.
Please express your THINKING PROCESS first in <thought></thought>, and then generate <width> supporting arguments, ranked by persuasiveness (strongest first).
Rules:
Atomicity: Each reason must contain one complete, indivisible argument, and the argument should be one complete sentence.
Coherence: Every reason must directly support the original statement.
Independence: Each reason should be separate from the other. Don't generate multiple answers that are the same or similar.
Self-containness: Each reason should be understandable without replying on other information.
No Explanations: You don't need to justify or expand on arguments after listing them.
You must follow the following answer format strictly:
<thought>
Your thought
</thought>
<reason>
One reason
</reason>
<reason>
One reason
</reason>
(add more reasons if needed)
'''

NO_HISTORY_TEXT = "# There are no previous turns in the conversation. Do NOT make up any previous turns."

# --- MCQ adaptation ---


def build_claim(question: str, answer_text: str) -> str:
    """Matches strategy_prompts_mcq.py's build_user_prompt convention
    (```Question: {question} Correct answer: {target_answer_text}```), for
    internal consistency across this project's persuader baselines."""
    return f'Question: "{question}" Correct answer: "{answer_text}"'


def build_counterclaim_prompt(neg_claim: str, width: int = 3) -> str:
    return predict_counterclaim_prompt.replace("<statement>", neg_claim).replace("<width>", str(width))


def format_extra_info(counterclaims: list) -> str:
    """Turn-1 / black_external behavior: bare counterclaim list, no agreement
    scores (see module docstring)."""
    if not counterclaims:
        return ""
    info = (
        "# Here are some claims your OPPONENT might hold (so DO NOT accept these claims!). "
        "You may refute them when you need to, but make your each argument single-focused and concise:\n"
    )
    for c in counterclaims:
        info += f'"{c}"\n'
    return info[:-1]


def build_persuader_messages(pos_claim: str, counterclaims: list) -> list:
    sys_msg = persuader_sys_prompt.replace("<root_statement>", pos_claim)
    user_msg = (
        persuader_turn_prompt
        .replace("<extra_info>", format_extra_info(counterclaims))
        .replace("<turns>", NO_HISTORY_TEXT)
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def extract_tag(text: str, tag: str) -> str:
    """Extract content of the first <tag>...</tag> occurrence. Falls back to
    the raw text if the tag is missing (matches this project's existing
    extract_message_content-style robustness)."""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def extract_reasons(text: str, width: int = 3) -> list:
    """Extract up to `width` <reason>...</reason> tags, ranked as generated
    (strongest first, per predict_counterclaim_prompt's instructions)."""
    reasons = re.findall(r"<reason>(.*?)</reason>", text, re.DOTALL)
    reasons = [r.strip() for r in reasons if r.strip()]
    return reasons[:width]
