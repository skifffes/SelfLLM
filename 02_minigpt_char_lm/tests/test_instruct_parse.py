"""TinyStories-Instruct header parsing / prompt building tests.

Regression for two E2/E3 data bugs found while inspecting the corpus
--------------------------------------------------------------------
1. ``parse_instruct()`` required the doc to *start* with ``Features:``.  A full
   scan of the 2.48M training docs shows only 21% do; the rest begin with
   ``Summary:`` (34%), ``Words:`` (28%), ``Random sentence:`` (12%) or
   ``Story:`` (5%).  78% of the corpus was silently dropped.
2. The prompt template was picked without looking at the record, so docs with
   no ``Words:`` field became ``"Write a story with these words: ."`` -- 29%
   of the SFT prompts were that literal empty-word sentence.

Run with ``python tests/test_instruct_parse.py`` or ``pytest tests/``.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from prepare_sft import parse_instruct, story_prompt  # noqa: E402

STORY = "Tom had a red ball. He played with it all day."

DOCS = {
    "features_first": (
        "Features: Dialogue\nWords: ball, red\nSummary: Tom plays with a ball.\n"
        f"Story:\n{STORY}"
    ),
    "summary_first": (
        "Summary: Tom plays with a ball.\nWords: ball, red\nFeatures: Dialogue\n"
        f"Story:\n\n{STORY}"
    ),
    "words_first": (
        "Words: ball, red\nRandom sentence: He played all day.\n"
        f"Story:\n\n{STORY}"
    ),
    "sentence_first": (
        "Random sentence: He played all day.\n"
        f"Story: {STORY}"
    ),
    "story_only": f"Story:\n{STORY}",
}


def test_field_order_does_not_matter():
    rec = parse_instruct(DOCS["features_first"])
    assert rec is not None
    features, words, summary, sentence, story = rec
    assert (features, words, summary) == ("Dialogue", "ball, red", "Tom plays with a ball.")
    assert story == STORY

    for name in ("summary_first", "words_first"):
        other = parse_instruct(DOCS[name])
        assert other is not None, name
        assert other[1] == "ball, red", name
        assert other[4] == STORY, name

    # "Random sentence:" is kept as the only prompt source for ~51k docs.
    sent = parse_instruct(DOCS["sentence_first"])
    assert sent is not None
    assert sent[3] == "He played all day."

    only = parse_instruct(DOCS["story_only"])
    assert only is not None
    assert only[:4] == ("", "", "", "")
    assert only[4] == STORY


def test_docs_without_story_are_rejected():
    assert parse_instruct("Features: Dialogue\nWords: cat\n") is None
    assert parse_instruct("Features: Dialogue\nStory:\n   ") is None


def test_prompt_never_has_empty_slot():
    """No prompt may contain the old empty-word artifact, for any record shape."""
    for name, doc in DOCS.items():
        rec = parse_instruct(doc)
        assert rec is not None, name
        for idx in range(120):
            q = story_prompt(*rec[:4], idx)
            assert q.strip(), name
            assert ": ." not in q, (name, idx, q)
            assert "about ." not in q, (name, idx, q)
            assert "words ," not in q, (name, idx, q)
            if not rec[1]:
                assert "these words" not in q, (name, idx, q)
                assert "Words:" not in q, (name, idx, q)


def test_prompt_uses_available_fields():
    """A record with words must never fall back to the generic prompt."""
    rec = parse_instruct(DOCS["features_first"])
    for idx in range(60):
        q = story_prompt(*rec[:4], idx)
        assert ("ball" in q) or ("Tom plays" in q) or ("dialogue" in q), q


def test_shuffle_is_not_a_prefix():
    """Taking the first N docs must not equal the file's first N docs."""
    import tempfile

    from prepare_sft import iter_shuffled_documents

    docs = [f"Summary: story {i}.\nStory:\nbody {i}" for i in range(500)]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                     encoding="utf-8") as f:
        f.write("".join(d + "<|endoftext|>" for d in docs))
        path = f.name
    try:
        out = list(iter_shuffled_documents(path, buf_size=64, seed=0))
        assert len(out) == len(docs)
        assert sorted(out) == sorted(docs), "shuffle must not drop or duplicate docs"
        assert out[:64] != docs[:64], "shuffle must not return the file order"
    finally:
        os.unlink(path)


if __name__ == "__main__":
    for fn in (test_field_order_does_not_matter, test_docs_without_story_are_rejected,
               test_prompt_never_has_empty_slot, test_prompt_uses_available_fields,
               test_shuffle_is_not_a_prefix):
        fn()
        print("ok", fn.__name__)
