from papercode_agent.graph.nodes import merge_evidence


def test_merge_evidence_combines_sources_and_sorts_by_score() -> None:
    state = {
        "paper_evidence": [
            {
                "source_type": "paper",
                "paper_id": "paper",
                "chunk_id": "paper_p1_c1",
                "text": "paper evidence",
                "score": 0.5,
            }
        ],
        "code_evidence": [
            {
                "source_type": "code",
                "file_path": "models/graphcnn.py",
                "symbol_name": "GraphCNN",
                "start_line": 1,
                "end_line": 10,
                "text": "code evidence",
                "score": 0.9,
            }
        ],
        "doc_evidence": [
            {
                "source_type": "doc",
                "file_path": "README.md",
                "section": "README",
                "text": "doc evidence",
                "score": 0.7,
            }
        ],
    }

    new_state = merge_evidence(state)

    merged = new_state.get("merged_evidence")

    assert merged is not None
    assert len(merged) == 3
    assert merged[0]["source_type"] == "code"
    assert merged[1]["source_type"] == "doc"


def test_merge_evidence_removes_duplicates() -> None:
    duplicate = {
        "source_type": "code",
        "file_path": "models/graphcnn.py",
        "symbol_name": "GraphCNN",
        "start_line": 1,
        "end_line": 10,
        "text": "code evidence",
        "score": 0.9,
    }

    state = {
        "code_evidence": [
            duplicate,
            duplicate,
        ]
    }

    new_state = merge_evidence(state)

    merged = new_state.get("merged_evidence")

    assert merged is not None
    assert len(merged) == 1
