"""Post-hoc numeric extraction for diagnosis, independent of the original strict score."""
import re


def numeric(text, tokens, limit):
    # A sample at the cap may end on an intermediate result. Do not infer its answer.
    if tokens >= limit:
        return None
    value = text.strip().rstrip("。.!！").rstrip()
    # Final expression only. Never take an arbitrary digit sequence from a paragraph.
    value = re.sub(r"(?:\${1,2}|\\\]|\\\))\s*$", "", value).strip()
    for pat in (r"\\boxed\{\s*(-?\d+)\s*\}$", r"\*\*\s*(-?\d+)\s*\*\*$",
                r"(?:^|\n|=|：|:|是|得|\$)\s*(-?\d+)$"):
        found = re.search(pat, value)
        if found:
            return int(found[1])
    return None
