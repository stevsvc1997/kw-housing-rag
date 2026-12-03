"""LLM providers behind one small interface, so the pipeline can switch between the
Claude API and a local model served by LM Studio without touching anything else."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from kwrag.config import Settings


class LLMError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class LLM(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> Completion: ...

    def complete_json(self, system: str, user: str, schema: dict) -> dict: ...


class ClaudeLLM:
    def __init__(self, model: str, effort: str = "medium"):
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.name = f"anthropic:{model}"

    def _create(self, system: str, user: str, max_tokens: int, output_config: dict):
        try:
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config=output_config,
                # If the model declines a request, retry it on a fallback model chosen by the
                # API instead of returning an empty answer.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except self._anthropic.AuthenticationError as e:
            raise LLMError("Claude API key is invalid. Check ANTHROPIC_API_KEY in .env.") from e
        except TypeError as e:
            # The SDK raises TypeError at request time when it finds no credentials at all.
            if "authentication" not in str(e).lower():
                raise
            raise LLMError(
                "No Claude credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY."
            ) from e
        except self._anthropic.RateLimitError as e:
            raise LLMError("Claude API rate limit reached. Try again shortly.") from e
        except self._anthropic.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from e
        except self._anthropic.APIConnectionError as e:
            raise LLMError("Could not reach the Claude API. Check your connection.") from e

        if response.stop_reason == "refusal":
            raise LLMError("The model declined to answer this request.")
        text = "".join(b.text for b in response.content if b.type == "text")
        return response, text

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> Completion:
        response, text = self._create(system, user, max_tokens, {"effort": self.effort})
        return Completion(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        _, text = self._create(
            system,
            user,
            4000,
            {"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        return json.loads(text)


class LMStudioLLM:
    """Any OpenAI-compatible local server; LM Studio listens on localhost:1234 by default."""

    def __init__(self, base_url: str, model: str):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise LLMError("Install the local extra: pip install -e .[local]") from e
        self.client = OpenAI(base_url=base_url, api_key="lm-studio")
        self.model = model or self._loaded_model()
        self.name = f"lmstudio:{self.model}"

    def _loaded_model(self) -> str:
        try:
            models = self.client.models.list().data
        except Exception as e:
            raise LLMError("Could not reach LM Studio. Is its local server running?") from e
        chat_models = [m.id for m in models if "embed" not in m.id.lower()]
        if not chat_models:
            raise LLMError("No chat model is loaded in LM Studio.")
        return chat_models[0]

    def complete(self, system: str, user: str, max_tokens: int = 4000) -> Completion:
        response = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=0.1,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        usage = response.usage
        return Completion(
            text=response.choices[0].message.content or "",
            model=self.model,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )

    def complete_json(self, system: str, user: str, schema: dict) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "result", "schema": schema, "strict": True},
            },
        )
        return json.loads(response.choices[0].message.content or "{}")


def get_llm(settings: Settings, model: str | None = None) -> LLM:
    if settings.llm_provider == "anthropic":
        return ClaudeLLM(model or settings.anthropic_model, settings.anthropic_effort)
    if settings.llm_provider == "lmstudio":
        return LMStudioLLM(settings.lmstudio_base_url, model or settings.lmstudio_model)
    raise LLMError(f"Unknown LLM_PROVIDER {settings.llm_provider!r}")
