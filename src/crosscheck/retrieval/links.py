"""Title links: find which documents a passage names (hand-written).

A bridge question ("Which Emmett's Mark actor also played in The Wire?") needs a
paragraph about an entity the question never names (John Doman). That paragraph
rarely ranks high for the question, but the first-hop paragraph names it:
"Emmett's Mark is a 2002 film starring John Doman ...". Following such names to
the documents with that title is how the retriever finds the second hop without
an LLM call.

Matching is greedy and left to right: at each capitalized word, take the longest
run of words that equals a document title, then continue after it. Titles are
compared without a trailing disambiguation, so "Johnny English (film series)"
matches "Johnny English" in the text (see `title_key`).
"""

import re

from qdrant_client import QdrantClient

from crosscheck.index.qdrant_store import registry_collection

TOKEN = re.compile(r"\w+|[^\w\s]")
DISAMBIGUATION = re.compile(r"\s*\([^)]*\)$")
MAX_TITLE_TOKENS = 16  # longer titles are never matched


def tokens(text: str) -> list[str]:
    """Words and single punctuation marks; curly apostrophes count as straight ones."""
    return TOKEN.findall(text.replace("’", "'"))


def title_key(title: str) -> str:
    """The form titles are matched in: tokens joined by one space, without a trailing
    "(...)" if at least two words remain.

    A one-word base is kept whole: "It (2017 film)" would otherwise match every "It".
    On the dev split this keeps 84% of bridge links (87% when always stripping)
    with 1.7 instead of 3.9 links per passage.
    """
    base = DISAMBIGUATION.sub("", title)
    return " ".join(tokens(base if len(re.findall(r"\w+", base)) >= 2 else title))


def find_mentions(text: str, titles: dict[str, list[str]], max_tokens: int) -> list[str]:
    """doc_ids of the titles named in `text`, in order of first mention.

    titles: title_key -> doc_ids with that key (several documents can share one).
    """
    toks = tokens(text)
    found: list[str] = []
    i = 0
    while i < len(toks):
        if not (toks[i][0].isupper() or toks[i][0].isdigit()):
            i += 1
            continue
        for n in range(min(max_tokens, len(toks) - i), 0, -1):  # longest match first
            doc_ids = titles.get(" ".join(toks[i : i + n]))
            if doc_ids:
                found += doc_ids
                i += n
                break
        else:
            i += 1
    return list(dict.fromkeys(found))


class TitleIndex:
    """Every document title in one index, kept in memory (about 10 MB for 46k titles).

    Read from the Qdrant document registry and read again whenever the number of
    documents there changes, so uploads, deletions and documents indexed by
    another process (scripts/quickstart.py) are picked up by the next search.
    A deletion and an upload between two searches leave the count unchanged; the
    new title is then picked up after the next change.
    """

    def __init__(self, client: QdrantClient, index_name: str):
        self.client = client
        self.registry = registry_collection(index_name)
        self._titles: dict[str, list[str]] = {}
        self._max_tokens = 0
        self._count = -1

    def mentioned_in(self, texts: list[str]) -> list[list[str]]:
        """For each text, the doc_ids of the titles it names."""
        self.refresh()
        return [find_mentions(t, self._titles, self._max_tokens) for t in texts]

    def refresh(self) -> None:
        """Read all titles again if the number of documents changed (4 s for 46k)."""
        count = self.client.count(self.registry, exact=True).count
        if count == self._count:
            return
        titles: dict[str, list[str]] = {}
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.registry, limit=1000, offset=offset, with_payload=["doc_id", "title"]
            )
            for p in points:
                key = title_key(p.payload["title"])
                if key:
                    titles.setdefault(key, []).append(p.payload["doc_id"])
            if offset is None:
                break
        self._titles = titles
        self._max_tokens = min(
            max((len(k.split(" ")) for k in titles), default=0), MAX_TITLE_TOKENS
        )
        self._count = count
