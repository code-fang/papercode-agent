from papercode_agent.llm.deepseek_client import ChatMessage
from papercode_agent.main import llm_test


class FakeDeepSeekClient:
    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []

    def generate(self, messages: list[ChatMessage], temperature: float = 0.2) -> str:
        self.messages = messages
        return "DeepSeek client works"


def test_llm_test_sends_prompt_to_client(capsys) -> None:
    client = FakeDeepSeekClient()

    llm_test("hello deepseek", client=client)

    captured = capsys.readouterr()

    assert "DeepSeek client works" in captured.out
    assert client.messages[0].role == "system"
    assert client.messages[1].role == "user"
    assert client.messages[1].content == "hello deepseek"
