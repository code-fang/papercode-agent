from papercode_agent.graph.nodes import generate_answer, verify_answer
from papercode_agent.graph.nodes import refine_query, should_refine_or_end


def test_refine_query_updates_search_query_and_retry_count() -> None:
    state = {
        "user_question": "论文中的 graph pooling 在代码哪里实现？",
    }

    new_state = refine_query(state)

    assert new_state.get("search_query") == "graph pooling"
    assert new_state.get("retry_count") == 1


def test_should_refine_when_more_evidence_needed_and_retry_available() -> None:
    state = {
        "verification_result": {"need_more_evidence": True},
        "retry_count": 1,
    }

    assert should_refine_or_end(state) == "refine_query"


def test_should_end_after_two_retries() -> None:
    state = {
        "verification_result": {"need_more_evidence": True},
        "retry_count": 2,
    }

    assert should_refine_or_end(state) == "end"

def test_generate_answer_uses_merged_evidence() -> None:
    state = {
        "user_question": "graph pooling",
        "merged_evidence": [
            {
                "source_type": "paper",
                "paper_id": "paper",
                "page": 1,
                "chunk_id": "paper_p1_c1",
                "text": "The paper discusses graph pooling.",
                "score": 1.0,
            },
            {
                "source_type": "code",
                "file_path": "models/graphcnn.py",
                "symbol_name": "GraphCNN",
                "symbol_type": "class",
                "start_line": 1,
                "end_line": 10,
                "text": "class GraphCNN: pass",
                "score": 1.0,
            },
            {
                "source_type": "doc",
                "file_path": "README.md",
                "section": "README",
                "text": "Graph pooling is described in the README.",
                "score": 0.7,
            },
        ],
    }

    new_state = generate_answer(state)

    answer = new_state.get("final_answer", "")

    assert "page=1" in answer
    assert "GraphCNN" in answer
    assert "项目文档依据：" in answer
    assert "README.md" in answer


def test_verify_answer_uses_merged_evidence() -> None:
    state = {
        "merged_evidence": [
            {
                "source_type": "paper",
                "paper_id": "paper",
                "page": 1,
                "chunk_id": "paper_p1_c1",
                "text": "paper evidence",
                "score": 0.8,
            },
            {
                "source_type": "code",
                "file_path": "models/graphcnn.py",
                "symbol_name": "GraphCNN",
                "symbol_type": "class",
                "start_line": 1,
                "end_line": 10,
                "text": "code evidence",
                "score": 0.6,
            },
        ],
    }

    new_state = verify_answer(state)

    verification = new_state.get("verification_result")

    assert verification is not None
    assert verification["is_supported"] is True
    assert verification["confidence"] == 0.7
