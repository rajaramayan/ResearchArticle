"""Claude access: structured output, caching, usage recording and error classification."""
from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Protocol, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from config import get_settings, secret
from database.models import ApiUsage, LLMCache
from database.schema import session_scope
from monitoring.cost_monitor import check_budget, estimate_cost
from services.errors import (
    BudgetExceeded, ConfigurationError, FatalError, InvalidModelOutput, ModelRefusal, ServiceUnavailable,
)

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class LLM(Protocol):
    def structured(self, *, project_id: str, agent: str, system: str, prompt: str, schema: type[T],
                   context: str = "", use_cache: bool = True) -> T: ...


class AnthropicService:
    """The production LLM. Tests use a fake with the same `structured` method."""

    def __init__(self, client: anthropic.Anthropic | None = None) -> None:
        self._client = client

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            settings = get_settings()
            try:
                # Without an explicit key the SDK looks for its own credentials (ant auth login profile).
                self._client = anthropic.Anthropic(api_key=secret(settings.anthropic_api_key),
                                                   timeout=settings.anthropic_timeout_seconds, max_retries=4)
            except anthropic.AnthropicError as exc:
                raise ConfigurationError(f"Claude credentials are missing: {exc}") from exc
        return self._client

    def test_connection(self) -> str:
        """Free call that proves the credentials and the model name are valid."""
        model = get_settings().anthropic_model
        return self._call(lambda: self.client.models.retrieve(model)).id

    def structured(self, *, project_id: str, agent: str, system: str, prompt: str, schema: type[T],
                   context: str = "", use_cache: bool = True) -> T:
        settings = get_settings()
        json_schema = anthropic.transform_schema(schema)
        key = hashlib.sha256(json.dumps(
            [project_id, settings.anthropic_model, settings.anthropic_effort, system, context, prompt, json_schema],
            sort_keys=True).encode()).hexdigest()
        if use_cache and settings.llm_cache_enabled:
            with session_scope() as session:
                hit = session.scalar(select(LLMCache.response).where(LLMCache.cache_key == key))
            if hit:
                return schema.model_validate_json(hit)

        with session_scope() as session:
            within_budget = check_budget(session, project_id)
        if not within_budget:
            raise BudgetExceeded("The project's API budget limit has been reached. Raise it to continue.")

        content: list[dict[str, Any]] = []
        if context:
            # The shared project context comes first so later calls read it from the prompt cache.
            content.append({"type": "text", "text": context, "cache_control": {"type": "ephemeral"}})
        content.append({"type": "text", "text": prompt})
        request: dict[str, Any] = {
            "model": settings.anthropic_model,
            "max_tokens": settings.anthropic_max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": settings.anthropic_effort,
                              "format": {"type": "json_schema", "schema": json_schema}},
        }
        if settings.anthropic_refusal_fallback:
            request |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}

        def send():
            with self.client.beta.messages.stream(**request) as stream:
                return stream.get_final_message()

        message = self._call(send)
        self._record(project_id, agent, message)
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            raise ModelRefusal(f"Claude declined this request (category: {getattr(details, 'category', None)}).")
        if message.stop_reason != "end_turn":
            raise InvalidModelOutput(f"Claude stopped early: {message.stop_reason}")
        text = next((b.text for b in reversed(message.content) if b.type == "text"), "")
        try:
            result = schema.model_validate_json(text)
        except ValidationError as exc:
            raise InvalidModelOutput(f"The response did not match {schema.__name__}: "
                                     f"{exc.error_count()} validation errors") from exc
        if settings.llm_cache_enabled:
            self._store(project_id, key, result)
        return result

    @staticmethod
    def _store(project_id: str, key: str, result: BaseModel) -> None:
        try:
            with session_scope() as session:
                row = session.scalar(select(LLMCache).where(LLMCache.cache_key == key))
                if row:
                    row.response = result.model_dump_json()
                else:
                    session.add(LLMCache(project_id=project_id, cache_key=key, response=result.model_dump_json()))
        except IntegrityError:
            pass  # another worker stored the same answer first

    @staticmethod
    def _call(function):
        try:
            return function()
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            raise ConfigurationError(f"Claude rejected the credentials ({exc.status_code}).") from exc
        except anthropic.NotFoundError as exc:
            raise ConfigurationError(f"Model {get_settings().anthropic_model} is not available to this account.") from exc
        except anthropic.RateLimitError as exc:
            raise ServiceUnavailable("The Claude rate limit was reached.") from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500 or exc.status_code in (408, 409):
                raise ServiceUnavailable(f"Claude returned status {exc.status_code}.") from exc
            raise FatalError(f"Claude rejected the request ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ServiceUnavailable("Could not connect to Claude.") from exc
        except anthropic.AnthropicError as exc:
            raise ConfigurationError(f"Claude client error: {exc}") from exc
        except TypeError as exc:
            if "authentication" in str(exc).lower():
                raise ConfigurationError("Claude credentials are missing. Set ANTHROPIC_API_KEY.") from exc
            raise

    @staticmethod
    def _record(project_id: str, agent: str, message: Any) -> None:
        usage = message.usage
        write, read = usage.cache_creation_input_tokens or 0, usage.cache_read_input_tokens or 0
        with session_scope() as session:
            session.add(ApiUsage(
                project_id=project_id, agent=agent, model=message.model, input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens, cache_write_tokens=write, cache_read_tokens=read,
                cost_usd=estimate_cost(message.model, usage.input_tokens, usage.output_tokens, write, read),
                stop_reason=message.stop_reason or "", request_id=getattr(message, "_request_id", None) or ""))
