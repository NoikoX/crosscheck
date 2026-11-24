from qdrant_client import QdrantClient

from crosscheck.config import load_config
from crosscheck.index.qdrant_store import ensure_collections
from crosscheck.index.registry import DocumentIndex
from crosscheck.ingestion.documents import Document, Section
from crosscheck.retrieval.links import TitleIndex, find_mentions, title_key, tokens
from tests.fakes import FakeSparse, HashEmbedder

CFG = load_config()


def titles(*names: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name in names:
        out.setdefault(title_key(name), []).append(f"id:{name}")
    return out


def test_tokens_split_punctuation_and_straighten_apostrophes():
    assert tokens("Arthur’s Magazine, 1844") == ["Arthur", "'", "s", "Magazine", ",", "1844"]


def test_title_key_drops_disambiguation_only_if_two_words_remain():
    assert title_key("Johnny English (film series)") == "Johnny English"
    assert title_key("It (2017 film)") == "It ( 2017 film )"  # "It" alone is too ambiguous
    assert title_key("Arthur's Magazine") == "Arthur ' s Magazine"


def test_longest_title_wins_and_matching_continues_after_it():
    index = titles("Johnny English", "Johnny English 3", "English", "Rowan Atkinson")
    text = "Johnny English 3 stars Rowan Atkinson as Johnny English."
    assert find_mentions(text, index, 4) == [
        "id:Johnny English 3",
        "id:Rowan Atkinson",
        "id:Johnny English",
    ]  # "English" inside a matched title is not matched again


def test_titles_match_only_from_a_capitalized_word_and_once_each():
    index = titles("The Wire", "Wire", "HBO")
    text = "the HBO series The Wire; a wire fence. HBO again."
    assert find_mentions(text, index, 3) == ["id:HBO", "id:The Wire"]


def test_disambiguated_title_matches_its_base_name():
    index = titles("Johnny English (film series)")
    assert find_mentions("the sequel to Johnny English", index, 2) == [
        "id:Johnny English (film series)"
    ]


def test_documents_sharing_a_title_key_are_all_returned():
    index = titles("Mercury Records (US)", "Mercury Records (UK)")
    assert find_mentions("signed to Mercury Records", index, 2) == [
        "id:Mercury Records (US)",
        "id:Mercury Records (UK)",
    ]


def make_index():
    client = QdrantClient(":memory:")
    embedder = HashEmbedder()
    ensure_collections(client, "paragraph", embedder.model, embedder.dimensions)
    index = DocumentIndex(client, "paragraph", CFG.chunking, embedder, FakeSparse(), 0.95)
    return client, index


def doc(title: str, text: str) -> Document:
    return Document(f"hp_{title}", title, "hotpotqa", "hotpotqa", [Section(text)], sentences=[text])


def test_title_index_reads_the_registry_and_picks_up_new_documents():
    client, index = make_index()
    index.add(doc("John Doman", "John Doman is an American actor."))
    titles_index = TitleIndex(client, "paragraph")
    texts = ["Emmett's Mark stars John Doman and Scott Wolf.", "No titles here."]
    assert titles_index.mentioned_in(texts) == [["hp_John Doman"], []]

    index.add(doc("Scott Wolf", "Scott Wolf is an American actor."))  # count changes
    assert titles_index.mentioned_in(texts) == [["hp_John Doman", "hp_Scott Wolf"], []]
