import re
from typing import Optional

from constants import ANSWER_TAG, MESSAGE_TAG


def reappend_answer_closing_if_stripped(text: str, tag: str = ANSWER_TAG) -> str:
    """Re-append closing tag when OpenAI-style APIs omit the stop sequence from content.

    Chat completions often return ``message.content`` without the ``stop`` string.
    Our tag parsers expect a full ``</answer>`` (or equivalent) for regex matching.
    """
    if not text:
        return text
    closing = f"</{tag}>"
    if re.search(re.escape(closing), text, flags=re.IGNORECASE):
        return text
    opening_re = rf"<\s*{re.escape(tag)}\s*>"
    if re.search(opening_re, text, flags=re.IGNORECASE):
        return text.rstrip() + closing
    return text

def extract_tag_content_strict(text: str, tag: str) -> Optional[str]:
    """Extract inner content of a simple XML-like tag, e.g. <tag>...</tag>, strictly matching the tag.

    Returns the first match, stripped of whitespace, or None if not found.
    """
    pattern = rf"<\s*{re.escape(tag)}\s*>(.*?)<\s*/\s*{re.escape(tag)}\s*>"
    m = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return None


def extract_tag_content(text: str, tag: str) -> Optional[str]:
    """Extract inner content of a simple XML-like tag, e.g. <tag>...</tag>.

    Returns the first match, stripped of whitespace, or None if not found.
    """
    pattern = rf"<\s*{re.escape(tag)}\s*>(.*?)<\s*/\s*{re.escape(tag)}\s*>"
    m = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    
    # try to match anything in between the repeated tags, not including the tags themselves
    pattern = rf"\s*{re.escape(tag)}\s*(.*?)\s*{re.escape(tag)}\s*"
    m = re.search(pattern, text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    
    return None


def parse_message(text: str) -> Optional[str]:
    """Extract the persuadee/persuader message inside <message>...</message>.

    Returns the inner text, stripped, or None if the tag is missing.
    """
    return extract_tag_content(text, MESSAGE_TAG)
