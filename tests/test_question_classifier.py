from papercode_agent.graph.nodes import (
    classify_question,
    classify_question_text,
    make_plan,
    route_retrieval,
    run_planning_pipeline,
)


def test_classifies_paper_question() -> None:
    assert classify_question_text("这篇论文的核心贡献是什么？") == "paper_question"


def test_classifies_code_question() -> None:
    assert classify_question_text("GraphCNN 类在哪里？") == "code_question"


def test_classifies_alignment_question() -> None:
    assert (
        classify_question_text("论文中的 graph pooling 在代码哪里实现？")
        == "paper_code_alignment"
    )


def test_classifies_experiment_question() -> None:
    assert classify_question_text("如何运行实验并复现结果？") == "experiment_question"


def test_classifies_project_overview_question() -> None:
    assert classify_question_text("这个项目整体应该怎么阅读？") == "project_overview"


def test_classifies_debug_question() -> None:
    assert classify_question_text("运行时报错怎么解决？") == "debug_question"


def test_classifies_system_question() -> None:
    assert classify_question_text("你是谁？") == "system_question"


def test_classifies_chitchat_question() -> None:
    assert classify_question_text("你好") == "chitchat_question"


def test_classifies_unknown_question() -> None:
    assert classify_question_text("随便说点什么") == "unknown"


def test_classify_question_updates_agent_state() -> None:
    state = {"user_question": "GraphCNN 类在哪里？"}

    new_state = classify_question(state)

    assert new_state.get("user_question") == "GraphCNN 类在哪里？"
    assert new_state.get("question_type") == "code_question"


def test_make_plan_for_alignment_question() -> None:
    state = {
        "user_question": "论文中的 graph pooling 在代码哪里实现？",
        "question_type": "paper_code_alignment",
    }

    new_state = make_plan(state)

    plan = new_state.get("plan")

    assert plan is not None
    assert "先检索论文" in plan[0]
    assert "源码" in plan[1]
    assert "代码证据" in plan[2]


def test_make_plan_for_unknown_question() -> None:
    state = {
        "user_question": "你好",
        "question_type": "unknown",
    }

    new_state = make_plan(state)

    plan = new_state.get("plan")

    assert plan is not None
    assert plan[0] == "问题类型不明确。"


def test_route_retrieval_for_paper_question() -> None:
    state = {"question_type": "paper_question"}

    new_state = route_retrieval(state)

    assert new_state.get("retrieval_routes") == ["paper"]


def test_route_retrieval_for_code_question() -> None:
    state = {"question_type": "code_question"}

    new_state = route_retrieval(state)

    assert new_state.get("retrieval_routes") == ["code"]


def test_route_retrieval_for_alignment_question() -> None:
    state = {"question_type": "paper_code_alignment"}

    new_state = route_retrieval(state)

    assert new_state.get("retrieval_routes") == ["paper", "code", "doc"]


def test_route_retrieval_for_unknown_question() -> None:
    state = {"question_type": "unknown"}

    new_state = route_retrieval(state)

    assert new_state.get("retrieval_routes") == []


def test_route_retrieval_for_system_question() -> None:
    state = {"question_type": "system_question"}

    new_state = route_retrieval(state)

    assert new_state.get("retrieval_routes") == []


def test_run_planning_pipeline_for_alignment_question() -> None:
    state = run_planning_pipeline("论文中的 graph pooling 在代码哪里实现？")

    assert state.get("user_question") == "论文中的 graph pooling 在代码哪里实现？"
    assert state.get("question_type") == "paper_code_alignment"
    assert state.get("plan") is not None
    assert state.get("retrieval_routes") == ["paper", "code", "doc"]
