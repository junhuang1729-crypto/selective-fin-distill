"""Two parsers on exactly the same completions."""

import re
import json
import math
from src.prepare import LABELS


def parse_json(output):
    # Strict JSON. Do not give free credit for a label in an unparseable response.
    try:
        obj = json.loads(output.strip())
        if not isinstance(obj, dict) or set(obj) != {"label", "confidence"}:
            return -1, -1.0
        y = LABELS.index(obj["label"])
        q = obj["confidence"]
        if type(q) not in (int, float) or not math.isfinite(q) or not 0 <= q <= 1:
            return -1, -1.0
        return y, float(q)
    except (ValueError, KeyError, TypeError):
        return -1, -1.0


def parse_wrapped(output):
    """Only strip a single whole Markdown fence. No label matching or completion."""
    m = re.fullmatch(r"\x60{3}(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", output.strip(), flags=re.S | re.I)
    return parse_json(m[1] if m else output)
