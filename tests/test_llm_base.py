import pytest

import llm.anthropic_provider
import llm.gemini_provider
import llm.openai_provider
from llm.base import LLMError, create_provider


@pytest.mark.parametrize(
    "name, module, class_name",
    [
        ("gemini", llm.gemini_provider, "GeminiProvider"),
        ("openai", llm.openai_provider, "OpenAIProvider"),
        ("anthropic", llm.anthropic_provider, "AnthropicProvider"),
    ],
)
def test_create_provider_picks_the_adapter(monkeypatch, name, module, class_name):
    monkeypatch.setattr(module, class_name, lambda: f"{name} provider")

    assert create_provider(name) == f"{name} provider"


def test_unknown_provider_raises():
    with pytest.raises(LLMError, match="Unknown LLM_PROVIDER 'mistral'"):
        create_provider("mistral")
