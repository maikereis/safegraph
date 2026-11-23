import pytest

from safegraph_qa.core.ports import ChatModelUnavailableError
from safegraph_qa.text_retrieval.corpus import STANDARD_TAGS, Chunk, chunk_text, detect_tag, load_corpus, word_windows
from safegraph_qa.text_retrieval.embeddings import EmbeddingIndex, HashingEmbedder, OllamaEmbedder


@pytest.mark.parametrize(
    ("filename", "tag"),
    [
        ("WEG_manual.txt", "weg"),
        ("WEG-WMO-safe-area-50033244-manual-en.txt", "weg"),
        ("3GZF500730-85 Rev H ML_05_LQP_en.txt", "abb"),
        ("abb-manual.txt", "abb"),
        ("NR-06-atualizada-2022-1.txt", "nr06"),
        ("nr_12.txt", "nr12"),
        ("NR20.txt", "nr20"),
        ("ISO-31000-2018.txt", "iso31000"),
        ("IEC 31010.txt", "iso31010"),
        ("iso_guide_73.txt", "guide73"),
        ("notes.txt", None),
        ("wegener.txt", None),  # substring of a word, not a token
    ],
)
def test_detect_tag(filename, tag):
    assert detect_tag(filename) == tag


def test_word_windows_overlap_and_stop():
    windows = list(word_windows([str(i) for i in range(450)], size=200, overlap=50))
    assert [w[0] for w in windows] == ["0", "150", "300"]
    assert windows[-1][-1] == "449"


def test_chunk_text_drops_tiny_scraps():
    assert chunk_text("weg", "word " * 10) == []
    chunks = chunk_text("weg", "word " * 250)
    assert [c.chunk_id for c in chunks] == ["weg#0000", "weg#0001"]
    assert all(c.source_file == "weg" for c in chunks)


def test_load_corpus_skips_unrecognized_and_excludes(corpus_dir, caplog):
    chunks = load_corpus(corpus_dir)
    assert {c.source_file for c in chunks} == {"weg", "abb", "nr10", "iso31000"}
    assert "notes.txt" in caplog.text

    narrow = load_corpus(corpus_dir, exclude_tags=STANDARD_TAGS)
    assert "iso31000" not in {c.source_file for c in narrow}


def test_load_corpus_missing_dir_logs_error(tmp_path, caplog):
    assert load_corpus(tmp_path / "nope") == []
    assert "No recognized corpus files" in caplog.text


def test_vector_ranks_relevant_chunk_first(text_index):
    top_chunk, score = text_index.retrieve("terminal box de-energized ABB", k=3)[0]
    assert top_chunk.source_file == "abb"
    assert 0 < score <= 1
    assert len(text_index.retrieve("anything", k=3)) == 3


def test_vector_rejects_empty_corpus():
    with pytest.raises(ValueError, match="No chunks"):
        EmbeddingIndex([], HashingEmbedder())


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(64)
        self.texts: list[str] = []

    def embed(self, texts):
        self.texts.extend(texts)
        return super().embed(texts)


CHUNKS = [Chunk("weg#0001", "weg", "regrease the bearing every 25000 hours"),
          Chunk("abb#0001", "abb", "disconnect the supply cables before the insulation test")]


def test_chunk_embeddings_are_cached_and_invalidated_by_content(tmp_path):
    first = CountingEmbedder()
    EmbeddingIndex(CHUNKS, first, tmp_path)
    assert len(first.texts) == 2
    second = CountingEmbedder()
    index = EmbeddingIndex(CHUNKS, second, tmp_path)
    assert second.texts == []  # loaded from the cache
    assert index.retrieve("insulation test", k=1)[0][0].chunk_id == "abb#0001" and second.texts == ["insulation test"]
    changed = CountingEmbedder()
    EmbeddingIndex([*CHUNKS[:1], Chunk("abb#0001", "abb", "different text")], changed, tmp_path)
    assert len(changed.texts) == 2  # a changed chunk is a cache miss


def test_prefixes_are_applied_to_queries_and_documents():
    embedder = CountingEmbedder()
    EmbeddingIndex(CHUNKS, embedder, query_prefix="search_query: ", document_prefix="search_document: ").retrieve("x")
    assert embedder.texts == ["search_document: " + c.text for c in CHUNKS] + ["search_query: x"]


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self):
        self.requests = []

    def post(self, url, json, timeout):
        self.requests.append(json)
        return FakeResponse({"embeddings": [[float(len(t)), 1.0] for t in json["input"]]})


def test_ollama_embedder_batches_and_sends_the_model():
    session = FakeSession()
    vectors = OllamaEmbedder("bge-m3", batch_size=2, session=session).embed(["a", "bb", "ccc"])
    assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert [r["input"] for r in session.requests] == [["a", "bb"], ["ccc"]]
    assert all(r["model"] == "bge-m3" and r["truncate"] for r in session.requests)
    assert all(r["options"] == {"num_gpu": 0} for r in session.requests)  # CPU by default
    OllamaEmbedder("bge-m3", on_gpu=True, session=session).embed(["a"])
    assert "options" not in session.requests[-1]


def test_ollama_embedder_reports_an_unavailable_server():
    import requests

    class Down:
        def post(self, *args, **kwargs):
            raise requests.ConnectionError("refused")

    with pytest.raises(ChatModelUnavailableError, match="ollama pull bge-m3"):
        OllamaEmbedder("bge-m3", session=Down()).embed(["a"])
