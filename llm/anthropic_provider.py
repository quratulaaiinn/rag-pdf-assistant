import json

import anthropic
from pydantic import BaseModel

import config
from llm.base import LLMError, LLMProvider, ToolCall

MAX_TOKENS = 4096  # required by the Messages API


class AnthropicProvider(LLMProvider):
    def __init__(self, api_key: str = config.ANTHROPIC_API_KEY, model: str = config.ANTHROPIC_MODEL):
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set in .env")
        if not model:
            raise LLMError("ANTHROPIC_MODEL is not set in .env")
        self.client = anthropic.Anthropic(api_key=api_key, timeout=60.0)
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]) -> str:
        # Structured outputs need additionalProperties false; all LLMAnswer fields are already required.
        schema = {**response_model.model_json_schema(), "additionalProperties": False}
        response = self._send(
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text:
            raise LLMError("Claude returned no text. The response may have been refused.")
        return text

    def start_conversation(self, user_prompt: str) -> list:
        return [{"role": "user", "content": user_prompt}]

    def request_tool_calls(
        self, system_prompt: str, messages: list, tools: list[dict], require_tool: bool = False
    ) -> list[ToolCall]:
        response = self._send(
            system=system_prompt,
            messages=messages,
            tools=[{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools],
            tool_choice={"type": "any"} if require_tool else {"type": "auto"},
        )
        # Send the assistant's content blocks back unchanged in the next request.
        messages.append({"role": "assistant", "content": response.content})
        return [
            ToolCall(name=block.name, arguments=block.input, id=block.id)
            for block in response.content
            if block.type == "tool_use"
        ]

    def add_tool_results(self, messages: list, results: list[tuple[ToolCall, dict]]) -> None:
        # All results for one assistant turn go back together in a single user message.
        content = [
            {"type": "tool_result", "tool_use_id": call.id, "content": json.dumps(result), "is_error": "error" in result}
            for call, result in results
        ]
        messages.append({"role": "user", "content": content})

    def _send(self, **kwargs):
        try:
            return self.client.messages.create(model=self.model, max_tokens=MAX_TOKENS, **kwargs)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise LLMError("Anthropic rejected the API key. Check ANTHROPIC_API_KEY in .env.") from e
        except anthropic.RateLimitError as e:
            raise LLMError("Anthropic rate limit reached. Wait a moment and try again.") from e
        # APITimeoutError is a subclass of APIConnectionError, so it must be caught first.
        except anthropic.APITimeoutError as e:
            raise LLMError("The request to Anthropic timed out. Please try again.") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("Could not reach Anthropic. Check your network connection.") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic returned an error ({e.status_code}): {e.message}") from e
