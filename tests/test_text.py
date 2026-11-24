from src.utils.text import contains_keyword, split_message, split_sentences


class TestKeywords:
    def test_whole_word_match(self):
        assert contains_keyword("hai kurisu apa kabar", ["kurisu"])

    def test_case_insensitive(self):
        assert contains_keyword("HAI KURISU", ["kurisu"])

    def test_substring_does_not_match(self):
        assert not contains_keyword("ayo main game", ["ai"])

    def test_punctuation_boundary(self):
        assert contains_keyword("kurisu, tolong", ["kurisu"])

    def test_empty_keywords_never_match(self):
        assert not contains_keyword("apa saja", [])
        assert not contains_keyword("apa saja", ["", "  "])

    def test_special_chars_are_escaped(self):
        assert contains_keyword("pakai c++ ya", ["c++"])


class TestSplitMessage:
    def test_short_text_single_chunk(self):
        assert split_message("halo") == ["halo"]

    def test_empty_returns_nothing(self):
        assert split_message("   ") == []

    def test_every_chunk_within_limit(self):
        text = " ".join(["kata"] * 1000)
        chunks = split_message(text, limit=100)
        assert len(chunks) > 1
        assert all(len(c) <= 100 for c in chunks)

    def test_no_content_lost(self):
        text = " ".join(f"w{i}" for i in range(500))
        chunks = split_message(text, limit=80)
        assert " ".join(chunks).split() == text.split()

    def test_hard_split_without_separators(self):
        chunks = split_message("x" * 250, limit=100)
        assert [len(c) for c in chunks] == [100, 100, 50]

    def test_prefers_paragraph_boundary(self):
        text = "a" * 50 + "\n\n" + "b" * 50
        assert split_message(text, limit=60) == ["a" * 50, "b" * 50]


class TestSplitSentences:
    def test_basic(self):
        assert split_sentences("Halo. Apa kabar? Baik!") == ["Halo.", "Apa kabar?", "Baik!"]

    def test_newlines_separate(self):
        assert split_sentences("satu\ndua") == ["satu", "dua"]

    def test_empty(self):
        assert split_sentences("  ") == []

    def test_no_terminal_punctuation(self):
        assert split_sentences("tanpa titik") == ["tanpa titik"]


import pytest as _pytest  # noqa: E402

from src.utils.text import is_join_request  # noqa: E402


@_pytest.mark.parametrize(
    "text",
    [
        "kurisu join",
        "kurisu join dong",
        "join vc",
        "@Kurisu join voice dong",
        "masuk ke voice dong",
        "ikut ke vc ya kurisu",
        "gabung ke channel voice",
        "kurisu join me",
        "can you join the voice chat?",
        "bisa join sini?",
        "Join voice!",
    ],
)
def test_join_requests_detected(text):
    assert is_join_request(text)


@_pytest.mark.parametrize(
    "text",
    [
        "kurisu halo",
        "aku join server baru kemarin dan seru banget kurisu",
        "ikut gue ke warung kurisu",
        "kenapa kamu join vc kemarin?",
        "kurisu masuk",  # terlalu ambigu tanpa kata voice
        "how do I join the beta program of that thing kurisu",
        "",
    ],
)
def test_non_join_requests_ignored(text):
    assert not is_join_request(text)
