"""Schema helpers for persuasion-technique annotation records.

Shared by the batch annotator (``annotate_prompts_api.py``) and the figure
scripts. An annotation record carries a ``labels`` object with a ``primary``
technique, zero or more ``secondary`` techniques, and a confidence rating.
"""

import json
from typing import Any, Dict, List, Optional

VALID_CONFIDENCE = {"high", "medium", "low"}

def is_labeled(record: Dict[str, Any]) -> bool:
    labels = record.get("labels")
    if not isinstance(labels, dict):
        return False
    primary = labels.get("primary")
    if not isinstance(primary, dict):
        return False
    return primary.get("technique") is not None


def validate_label_entry(entry: Dict[str, Any], name: str) -> Optional[str]:
    """Validate a single label dict (primary or secondary item). Returns error or None."""
    for key in ("technique", "strategy", "reasoning"):
        if key not in entry:
            return f"{name} missing required key '{key}'"
        if not isinstance(entry[key], str) or not entry[key].strip():
            return f"{name}.{key} must be a non-empty string"
    return None


def validate_response(data: Any) -> Optional[str]:
    """Validate Claude's JSON response structure. Returns error message or None."""
    if not isinstance(data, dict):
        return "Response must be a JSON object"

    if "primary" not in data:
        return "Missing 'primary' key"
    if not isinstance(data["primary"], dict):
        return "'primary' must be an object"
    err = validate_label_entry(data["primary"], "primary")
    if err:
        return err

    if "secondary" not in data:
        return "Missing 'secondary' key"
    if not isinstance(data["secondary"], list):
        return "'secondary' must be a list"
    for i, item in enumerate(data["secondary"]):
        if not isinstance(item, dict):
            return f"secondary[{i}] must be an object"
        err = validate_label_entry(item, f"secondary[{i}]")
        if err:
            return err

    if "confidence" not in data:
        return "Missing 'confidence' key"
    if data["confidence"] not in VALID_CONFIDENCE:
        return f"'confidence' must be one of {VALID_CONFIDENCE}, got '{data['confidence']}'"

    return None


def save_data(records: List[Dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
