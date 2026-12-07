import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel

import config
from llm.base import LLMError, LLMProvider, ToolCall


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str = config.GEMINI_API_KEY, model: str = config.GEMINI_MODEL):
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set in .env")
        if not model:
            raise LLMError("GEMINI_MODEL is not set in .env")
        self.client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60_000))
        self.model = model

    def generate(self, system_prompt: str, user_prompt: str, response_model: type[BaseModel]) -> str:
        response = self._send(
            user_prompt,
            types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=response_model,
            ),
        )
        if not response.text:
            raise LLMError("Gemini returned no text. The response may have been blocked.")
        return response.text

    def start_conversation(self, user_prompt: str) -> list:
        return [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]

    def request_tool_calls(
        self, system_prompt: str, messages: list, tools: list[dict], require_tool: bool = False
    ) -> list[ToolCall]:
        declarations = [
            types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["parameters"])
            for t in tools
        ]
        if require_tool:
            calling = types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.ANY, allowed_function_names=[t["name"] for t in tools])
        else:
            calling = types.FunctionCallingConfig(mode=types.FunctionCallingConfigMode.AUTO)
        response = self._send(
            messages,
            types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[types.Tool(function_declarations=declarations)],
                tool_config=types.ToolConfig(function_calling_config=calling),
                # Off so the SDK never runs tools itself; our registry and validation handle every call.
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        if not response.candidates or not response.candidates[0].content:
            raise LLMError("Gemini returned no response. It may have been blocked.")
        # Append the model's turn unchanged: it carries the thought signatures Gemini needs back.
        messages.append(response.candidates[0].content)
        return [ToolCall(name=fc.name, arguments=dict(fc.args or {}), id=fc.id) for fc in response.function_calls or []]

    def add_tool_results(self, messages: list, results: list[tuple[ToolCall, dict]]) -> None:
        parts = [types.Part.from_function_response(name=call.name, response=result, id=call.id) for call, result in results]
        messages.append(types.Content(role="user", parts=parts))

    def _send(self, contents, config: types.GenerateContentConfig) -> types.GenerateContentResponse:
        try:
            return self.client.models.generate_content(model=self.model, contents=contents, config=config)
        except errors.APIError as e:
            # An invalid key comes back as 400 INVALID_ARGUMENT, not 401.
            if e.code in (401, 403) or "API key not valid" in (e.message or ""):
                raise LLMError("Gemini rejected the API key. Check GEMINI_API_KEY in .env.") from e
            if e.code == 429:
                raise LLMError("Gemini rate limit or free-tier quota reached. Wait a minute and try again.") from e
            if e.code == 504:
                raise LLMError("The request to Gemini timed out. Please try again.") from e
            raise LLMError(f"Gemini returned an error ({e.code}): {e.message}") from e
        # The SDK sends requests with httpx2 and lets its transport errors through unchanged.
        except httpx2.TimeoutException as e:
            raise LLMError("The request to Gemini timed out. Please try again.") from e
        except httpx2.TransportError as e:
            raise LLMError("Could not reach Gemini. Check your network connection.") from e
