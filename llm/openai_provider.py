import json

import openai
from pydantic import BaseModel

import config
from llm.base import LLMError, LLMProvider, ToolCall


class OpenAIProvider(LLMProvider):
    def __init__(self, api_key: str = config.OPENAI_API_KEY, model: str = config.OPENAI_MODEL):
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set in .env")
        if not model:
            raise LLMError("OPENAI_MODEL is not set in .env")
        self.client = openai.OpenAI(api_key=api_key, timeout=60.0)
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]) -> str:
        # Strict mode needs additionalProperties false; all LLMAnswer fields are already required.
        schema = {**response_model.model_json_schema(), "additionalProperties": False}
        response = self._send(
            instructions=system_prompt,
            input=user_prompt,
            text={"format": {"type": "json_schema", "name": response_model.__name__, "schema": schema, "strict": True}},
        )
        if not response.output_text:
            raise LLMError("OpenAI returned no text. The response may have been refused.")
        return response.output_text

    def start_conversation(self, user_prompt: str) -> list:
        return [{"role": "user", "content": user_prompt}]

    def request_tool_calls(
        self, system_prompt: str, messages: list, tools: list[dict], require_tool: bool = False
    ) -> list[ToolCall]:
        response = self._send(
            instructions=system_prompt,
            input=messages,
            # strict=False because top_k is optional, which strict function schemas do not allow.
            tools=[
                {"type": "function", "name": t["name"], "description": t["description"], "parameters": t["parameters"], "strict": False}
                for t in tools
            ],
            tool_choice="required" if require_tool else "auto",
        )
        # Send every output item back unchanged, including any reasoning items.
        messages.extend(response.output)
        calls = []
        for item in response.output:
            if item.type == "function_call":
                try:
                    arguments = json.loads(item.arguments)
                except json.JSONDecodeError:
                    arguments = {}  # fails validation in execute_tool, so the model gets an error result
                calls.append(ToolCall(name=item.name, arguments=arguments, id=item.call_id))
        return calls

    def add_tool_results(self, messages: list, results: list[tuple[ToolCall, dict]]) -> None:
        for call, result in results:
            messages.append({"type": "function_call_output", "call_id": call.id, "output": json.dumps(result)})

    def _send(self, **kwargs):
        try:
            return self.client.responses.create(model=self.model, **kwargs)
        except openai.AuthenticationError as e:
            raise LLMError("OpenAI rejected the API key. Check OPENAI_API_KEY in .env.") from e
        except openai.RateLimitError as e:
            raise LLMError("OpenAI rate limit or quota reached. Wait a moment, or check your plan and billing.") from e
        # APITimeoutError is a subclass of APIConnectionError, so it must be caught first.
        except openai.APITimeoutError as e:
            raise LLMError("The request to OpenAI timed out. Please try again.") from e
        except openai.APIConnectionError as e:
            raise LLMError("Could not reach OpenAI. Check your network connection.") from e
        except openai.APIStatusError as e:
            raise LLMError(f"OpenAI returned an error ({e.status_code}): {e.message}") from e
