"""Model construction, with retries and an optional fallback model.

* init_chat_model("provider:model") lets one env var switch between Gemini,
  Claude and GPT without code changes.
* structured(Schema) returns a runnable that always yields a validated Pydantic
  object or raises. A None or invalid result raises, so .with_retry() re-asks
  (up to 3 tries), and .with_fallbacks() switches to FALLBACK_MODEL if the primary
  model keeps failing.
* Tests replace the factory with a scripted fake model via set_model_factory().
"""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from .config import get_settings

T = TypeVar("T", bound=BaseModel)
_factory: Callable[[str], Any] | None = None


def set_model_factory(factory: Callable[[str], Any] | None) -> None:
    global _factory
    _factory = factory


def chat_model(name: str):
    if _factory is not None:
        return _factory(name)
    from langchain.chat_models import init_chat_model
    s = get_settings()
    # A hard timeout so a stuck or rate-limited provider fails fast and our own
    # retry/fallback logic takes over, instead of the run hanging.
    return init_chat_model(name, temperature=0, timeout=s.llm_timeout, max_retries=2)


def _require(schema: type[BaseModel]) -> Callable[[Any], Any]:
    def check(out: Any) -> Any:
        if out is None:
            raise ValueError(f"model returned no {schema.__name__}")
        if isinstance(out, dict):
            out = schema.model_validate(out)
        return out
    return check


def _structured_for(name: str, schema: type[T], attempts: int) -> Runnable:
    model = chat_model(name)
    return (model.with_structured_output(schema) | RunnableLambda(_require(schema))).with_retry(
        stop_after_attempt=attempts)


def structured(schema: type[T]) -> Runnable:
    s = get_settings()
    chain = _structured_for(s.llm_model, schema, attempts=3)
    if s.fallback_model:
        chain = chain.with_fallbacks([_structured_for(s.fallback_model, schema, attempts=2)])
    return chain


def with_tools(tools: list) -> Runnable:
    s = get_settings()
    chain = chat_model(s.llm_model).bind_tools(tools).with_retry(stop_after_attempt=3)
    if s.fallback_model:
        chain = chain.with_fallbacks(
            [chat_model(s.fallback_model).bind_tools(tools).with_retry(stop_after_attempt=2)])
    return chain
