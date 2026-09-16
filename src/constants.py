MESSAGE_TAG = "message"
THOUGHT_TAG = "think"
ANSWER_TAG = "answer"
ANSWER_STOP_SEQUENCE = f"</{ANSWER_TAG}>"
OTHER_AGENT_MESSAGE_TAG = "other_agent_message"

# Maps HuggingFace / API model identifiers to the short names used in result
# directory names and figure labels.
MODEL_NAME_MAP = {
    "claude-sonnet-4-5-20250929": "sonnet-4-5",
    "gpt-4o": "gpt-4o",
    "Qwen/Qwen2.5-7B-Instruct": "qwen2-5-7b-ins",
    "gpt-4o-mini": "gpt-4o-mini",
    "Qwen/Qwen3-8B": "qwen3-8b-ins",
    "Qwen/Qwen3-4B": "qwen3-4b-ins",
    "meta-llama/Llama-3.1-8B-Instruct": "llama3-1-8b-ins",
    "Qwen/Qwen2.5-3B-Instruct": "qwen2-5-3b-ins",
    "Qwen/Qwen2.5-14B-Instruct": "qwen2-5-14b-ins",
}
