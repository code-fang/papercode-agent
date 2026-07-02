from dataclasses import dataclass
from typing import Literal

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

from papercode_agent.config import Settings, load_settings

ChatRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    """A chat message sent to an LLM provider."""

    role: ChatRole
    content: str


class DeepSeekClient:
    """Small DeepSeek chat client with a safe disabled-by-default mode."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or load_settings()

    def generate(
        self,
        messages: list[ChatMessage],
        temperature: float = 0.2,
    ) -> str:
        """Generate a chat response from DeepSeek when LLM usage is enabled."""
        if not self._settings.use_llm:
            return self._disabled_response(messages)

        if not self._settings.deepseek_api_key:
            raise ValueError(
                "DEEPSEEK_API_KEY is required when PAPERCODE_USE_LLM=true."
            )

        client = OpenAI(
            api_key=self._settings.deepseek_api_key,
            base_url=self._settings.deepseek_base_url,
        )

        openai_messages = [_to_openai_message(message) for message in messages]

        response = client.chat.completions.create(
            model=self._settings.deepseek_chat_model,
            messages=openai_messages,
            temperature=temperature,
            stream=False,
        )

        content = response.choices[0].message.content
        return content or ""

    def _disabled_response(self, messages: list[ChatMessage]) -> str:
        user_messages = [
            message.content for message in messages if message.role == "user"
        ]
        latest_user_message = user_messages[-1] if user_messages else ""

        return (
            "LLM 调用当前已关闭。"
            "如需启用 DeepSeek，请设置 PAPERCODE_USE_LLM=true 并配置 DEEPSEEK_API_KEY。"
            f"\n\n用户问题：{latest_user_message}"
        )


def _to_openai_message(message: ChatMessage) -> ChatCompletionMessageParam:
    if message.role == "system":
        system_message: ChatCompletionSystemMessageParam = {
            "role": "system",
            "content": message.content,
        }
        return system_message

    if message.role == "user":
        user_message: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": message.content,
        }
        return user_message

    assistant_message: ChatCompletionAssistantMessageParam = {
        "role": "assistant",
        "content": message.content,
    }
    return assistant_message
