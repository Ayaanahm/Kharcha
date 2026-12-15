from pathlib import Path

import pytest

from kharcha.tokenizers import registry

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = [
    "ज़िले में नए अस्पताल खोले जाएंगे।",
    "The district will open new hospitals.",
    "कल meeting है, please time pe aana 🙂",
    "மாவட்டத்தில் புதிய மருத்துவமனைகள் திறக்கப்படும்.",
]


@pytest.fixture(scope="module")
def toks():
    return registry(str(ROOT / "models"))


@pytest.mark.parametrize("text", SAMPLES)
def test_pieces_join_back_to_text(toks, text):
    for key, t in toks.items():
        pieces = t.pieces(text)
        assert "".join(pieces).replace("▁", " ").strip() == text.strip(), key
        assert len(pieces) == len(t.encode(text)), key


def test_bytes_count_is_utf8_length(toks):
    for text in SAMPLES:
        assert len(toks["bytes"].encode(text)) == len(text.encode("utf-8"))


def test_marks_rule_keeps_hindi_words_whole(toks):
    """The GPT-2 split rule cuts Hindi words at every vowel sign; ours keeps them as letters."""
    text = SAMPLES[0]
    ours = len(toks["bpe_hi_16k"].encode(text))
    gpt2_rule = len(toks["bpe_hi_16k_gpt2split"].encode(text))
    assert ours < gpt2_rule
    assert ours <= 10


def test_hindi_costs_more_than_english_on_mistral(toks):
    hi, en = SAMPLES[0], SAMPLES[1]
    t = toks["mistral_sp"]
    assert len(t.encode(hi)) / len(hi.encode("utf-8")) > 0
    assert len(t.encode(hi)) > len(t.encode(en))
