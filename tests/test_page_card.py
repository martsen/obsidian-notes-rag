"""Tests for the page card: one extra chunk per note with its title and description.

The card lets a query about the note's topic find the note even when no single
body chunk names the topic, while the body chunks stay unchanged for queries
about a specific passage.
"""

from obsidian_rag.indexer import IndexerConfig, chunk_markdown

CARD = IndexerConfig(page_card=True)


def note(frontmatter: str, body: str = "# Heading\n\nBody text of the note.") -> str:
    return f"---\n{frontmatter}\n---\n{body}"


class TestPageCardOff:
    def test_no_card_by_default(self):
        content = note('description: "What the note is about."')
        chunks = chunk_markdown(content, "notes/a.md")
        assert all("What the note is about." not in c.content for c in chunks)

    def test_default_config_has_page_card_off(self):
        assert IndexerConfig().page_card is False


class TestPageCardContent:
    def test_card_is_title_and_description(self):
        content = note('title: "Rare event statistics"\ndescription: "How to bound a crash rate."')
        chunks = chunk_markdown(content, "notes/a.md", config=CARD)
        assert chunks[0].content == "Rare event statistics\nHow to bound a crash rate."

    def test_body_chunks_unchanged(self):
        content = note('title: "T"\ndescription: "D."', "# Heading\n\nBody text of the note.")
        plain = chunk_markdown(content, "notes/a.md")
        with_card = chunk_markdown(content, "notes/a.md", config=CARD)
        assert [c.content for c in with_card[1:]] == [c.content for c in plain]
        assert [c.id for c in with_card[1:]] == [c.id for c in plain]

    def test_title_falls_back_to_first_h1(self):
        content = note('description: "D."', "Intro line.\n\n# Real title\n\nText.")
        chunks = chunk_markdown(content, "notes/a.md", config=CARD)
        assert chunks[0].content == "Real title\nD."

    def test_title_falls_back_to_file_name(self):
        content = note('description: "D."', "Just text, no heading.")
        chunks = chunk_markdown(content, "notes/some-page.md", config=CARD)
        assert chunks[0].content == "some-page\nD."

    def test_description_whitespace_collapsed(self):
        content = note('title: "T"\ndescription: >\n  first line\n  second line\n')
        chunks = chunk_markdown(content, "notes/a.md", config=CARD)
        assert chunks[0].content == "T\nfirst line second line"

    def test_card_heading_is_title(self):
        content = note('title: "T"\ndescription: "D."')
        card = chunk_markdown(content, "notes/a.md", config=CARD)[0]
        assert card.heading == "T"
        assert card.heading_level == 0

    def test_card_metadata_like_body_chunks(self):
        content = note('title: "T"\ndescription: "D."\ntags: [x]')
        chunks = chunk_markdown(content, "notes/a.md", config=CARD)
        assert chunks[0].metadata == chunks[1].metadata
        assert chunks[0].file_path == "notes/a.md"


class TestPageCardWhenSkipped:
    def test_no_card_without_description(self):
        content = note('title: "T"')
        chunks = chunk_markdown(content, "notes/a.md", config=CARD)
        assert chunks == chunk_markdown(content, "notes/a.md")

    def test_no_card_for_blank_description(self):
        content = note('title: "T"\ndescription: "   "')
        assert chunk_markdown(content, "notes/a.md", config=CARD) == chunk_markdown(content, "notes/a.md")

    def test_no_card_for_non_string_description(self):
        content = note('title: "T"\ndescription: [a, b]')
        assert chunk_markdown(content, "notes/a.md", config=CARD) == chunk_markdown(content, "notes/a.md")

    def test_no_card_without_frontmatter(self):
        content = "# Title\n\nText."
        assert chunk_markdown(content, "notes/a.md", config=CARD) == chunk_markdown(content, "notes/a.md")

    def test_card_alone_when_body_is_empty(self):
        content = note('title: "T"\ndescription: "D."', "")
        chunks = chunk_markdown(content, "notes/a.md", config=CARD)
        assert [c.content for c in chunks] == ["T\nD."]


class TestPageCardIds:
    def test_card_id_stable(self):
        content = note('title: "T"\ndescription: "D."')
        a = chunk_markdown(content, "notes/a.md", config=CARD)[0].id
        b = chunk_markdown(content, "notes/a.md", config=CARD)[0].id
        assert a == b

    def test_card_id_differs_from_body_ids(self):
        content = note('title: "T"\ndescription: "D."', "T\nD.")
        chunks = chunk_markdown(content, "notes/a.md", config=CARD)
        assert len({c.id for c in chunks}) == len(chunks)

    def test_card_id_changes_with_description(self):
        a = chunk_markdown(note('title: "T"\ndescription: "D one."'), "notes/a.md", config=CARD)[0].id
        b = chunk_markdown(note('title: "T"\ndescription: "D two."'), "notes/a.md", config=CARD)[0].id
        assert a != b


class TestPageCardConfig:
    def test_from_dict(self):
        assert IndexerConfig.from_dict({"preset": "prose", "page_card": True}).page_card is True

    def test_to_dict_includes_when_on(self):
        assert IndexerConfig(page_card=True).to_dict()["page_card"] is True

    def test_to_dict_omits_when_off(self):
        assert "page_card" not in IndexerConfig().to_dict()

    def test_round_trip(self):
        cfg = IndexerConfig(preset="prose", page_card=True)
        assert IndexerConfig.from_dict(cfg.to_dict()).page_card is True

    def test_preset_keeps_page_card(self):
        assert IndexerConfig(preset="prose", page_card=True).page_card is True
