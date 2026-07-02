from papercode_agent.indexing.bm25_index import BM25Index, IndexedDocument


def test_bm25_index_ranks_matching_documents() -> None:
    documents = [
        IndexedDocument(
            document_id="paper-1",
            text="graph pooling aggregates node representations",
            payload={"page": 3},
        ),
        IndexedDocument(
            document_id="paper-2",
            text="training accuracy and loss curves",
            payload={"page": 8},
        ),
    ]

    results = BM25Index(documents).search("graph pooling")

    assert len(results) == 1
    assert results[0].document.document_id == "paper-1"
    assert results[0].document.payload == {"page": 3}
    assert results[0].score == 1.0


def test_bm25_index_splits_snake_case_and_camel_case_terms() -> None:
    documents = [
        IndexedDocument(
            document_id="code-1",
            text="class GraphCNN: def next_layer_eps(self): pass",
            payload="code",
        )
    ]

    index = BM25Index(documents)

    assert index.search("Graph CNN")
    assert index.search("next layer eps")


def test_bm25_index_respects_top_k() -> None:
    documents = [
        IndexedDocument(document_id="doc-1", text="graph pooling", payload=1),
        IndexedDocument(document_id="doc-2", text="graph neural network", payload=2),
    ]

    results = BM25Index(documents).search("graph", top_k=1)

    assert len(results) == 1


def test_bm25_index_returns_empty_list_for_empty_or_unmatched_query() -> None:
    documents = [
        IndexedDocument(document_id="doc-1", text="graph pooling", payload=1),
    ]

    index = BM25Index(documents)

    assert index.search("") == []
    assert index.search("database compaction") == []
