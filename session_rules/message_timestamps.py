"""Gateway timestamp prefixes shared by replay and turn classification."""

import re


# Both the current human-readable form and the legacy ISO form are persisted
# in older sessions, sometimes more than once on the same message.
TIMESTAMP_PREFIX_RE = re.compile(
    r"^\[(?:"
    r"(?P<dow>[A-Z][a-z]{2}) "
    r"(?P<date>\d{4}-\d{2}-\d{2}) "
    r"(?P<time>\d{2}:\d{2}:\d{2})"
    r"(?: (?P<tz>[A-Za-z0-9_+\-/:]+))?"
    r"|(?P<iso>\d{4}-\d{2}-\d{2}T[^\]]+)"
    r")\]\s*"
)


def strip_gateway_timestamp_prefixes(text: str) -> str:
    """Return text without leading gateway stamps, for classification only."""
    while (match := TIMESTAMP_PREFIX_RE.match(text)) is not None:
        text = text[match.end():]
    return text
