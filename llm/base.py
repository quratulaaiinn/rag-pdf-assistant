from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import BaseModel

import config


class LLMError(Exception):
    """A provider failure with a message that is safe to show the user."""


@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str | None = None


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]) -> str:
        """Return the model's raw JSON text, requested to match response_model. The caller validates it."""

    # The message list is kept in the provider's own SDK format, so the model's turns are sent back
    # exactly as received. Callers only pass it along and never read or build its items.
    @abstractmethod
    def start_conversation(self, user_prompt: str) -> list: ...

    @abstractmethod
    def request_tool_calls(
        self, system_prompt: str, messages: list, tools: list[dict], require_tool: bool = False
    ) -> list[ToolCall]:
        """Send the conversation with tools available, append the model's reply to messages,
        and return the tool calls it asked for (empty when it is done).
        With require_tool the model must call one of the tools instead of answering in text."""

    @abstractmethod
    def add_tool_results(self, messages: list, results: list[tuple[ToolCall, dict]]) -> None: ...


def create_provider(name: str = config.LLM_PROVIDER) -> LLMProvider:
    # Imported here so only the selected provider's SDK is loaded.
    if name == "gemini":
        from llm.gemini_provider import GeminiProvider
        return GeminiProvider()
    if name == "openai":
        from llm.openai_provider import OpenAIProvider
        return OpenAIProvider()
    if name == "anthropic":
        from llm.anthropic_provider import AnthropicProvider
        return AnthropicProvider()
    raise LLMError(f"Unknown LLM_PROVIDER '{name}'. Use gemini, openai or anthropic.")
