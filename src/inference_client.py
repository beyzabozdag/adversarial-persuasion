"""
General-purpose LLM inference client.

Routes to Anthropic or OpenAI based on model name:
  - Model names containing "claude" → Anthropic
  - Everything else → OpenAI (also works with OpenAI-compatible endpoints like vLLM, Together, etc.)

Supports conversation memory, system prompts, streaming, and per-call parameter overrides.
"""

from __future__ import annotations

import os
import copy
import time
import logging
from dataclasses import dataclass, field
from typing import Any, Generator, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response wrapper
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    """Unified response object returned by InferenceClient."""

    text: str
    thinking: str = ""
    raw: Any = None
    model: str = ""
    provider: str = ""
    usage: dict = field(default_factory=dict)
    stop_reason: Optional[str] = None

    def __str__(self) -> str:
        return self.text


# ---------------------------------------------------------------------------
# Provider helpers
# ---------------------------------------------------------------------------

def _detect_provider(model_name: str) -> str:
    """Return 'anthropic' if *model_name* looks like a Claude model, else 'openai'."""
    return "anthropic" if "claude" in model_name.lower() else "openai"


def _build_anthropic_client(api_key: Optional[str] = None, base_url: Optional[str] = None):
    from anthropic import Anthropic

    kwargs: dict[str, Any] = {}
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    return Anthropic(**kwargs)


def _build_openai_client(api_key: Optional[str] = None, base_url: Optional[str] = None):
    from openai import OpenAI

    kwargs: dict[str, Any] = {}
    api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _build_async_anthropic_client(api_key: Optional[str] = None, base_url: Optional[str] = None):
    from anthropic import AsyncAnthropic

    kwargs: dict[str, Any] = {}
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    return AsyncAnthropic(**kwargs)


def _build_async_openai_client(api_key: Optional[str] = None, base_url: Optional[str] = None):
    from openai import AsyncOpenAI

    kwargs: dict[str, Any] = {}
    api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    kwargs["api_key"] = api_key
    if base_url:
        kwargs["base_url"] = base_url
    return AsyncOpenAI(**kwargs)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class InferenceClient:
    """A provider-agnostic LLM client with built-in conversation memory.

    Parameters
    ----------
    model : str
        Model identifier (e.g. ``"claude-sonnet-4-5-20250929"``, ``"gpt-4o"``,
        ``"Qwen/Qwen2.5-7B-Instruct"``).  If the name contains ``"claude"``
        the Anthropic SDK is used; otherwise the OpenAI SDK is used.
    system_prompt : str, optional
        An initial system prompt prepended to every request.
    api_key : str, optional
        Explicit API key.  Falls back to ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY``
        environment variables.
    base_url : str, optional
        Custom base URL (useful for vLLM, Together, or any OpenAI-compatible
        endpoint).
    temperature : float, optional
        Default sampling temperature.
    max_tokens : int, optional
        Default maximum number of tokens to generate.
    **client_kwargs
        Extra keyword arguments forwarded to the underlying SDK client
        constructor.

    Examples
    --------
    >>> client = InferenceClient("claude-sonnet-4-5-20250929", system_prompt="You are a helpful assistant.")
    >>> resp = client.chat("Hello!")
    >>> print(resp)

    >>> client = InferenceClient("Qwen/Qwen2.5-7B-Instruct", base_url="http://localhost:30000/v1")
    >>> resp = client.chat("Summarize this article …")

    >>> # Multi-turn with memory
    >>> client.chat("What is 2+2?")
    >>> client.chat("Now multiply the result by 3.")  # remembers previous answer
    >>> client.clear_memory()
    """

    def __init__(
        self,
        model: str,
        *,
        system_prompt: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **client_kwargs: Any,
    ) -> None:
        self.model = model
        self._provider = _detect_provider(model)
        self._system_prompt = system_prompt
        self._history: list[dict[str, str]] = []

        self._default_temperature = temperature
        self._default_max_tokens = max_tokens

        self._api_key = api_key
        self._base_url = base_url

        if self._provider == "anthropic":
            self._client = _build_anthropic_client(api_key=api_key, base_url=base_url)
        else:
            self._client = _build_openai_client(api_key=api_key, base_url=base_url)

        self._async_client: Any = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def provider(self) -> str:
        """Return ``'anthropic'`` or ``'openai'``."""
        return self._provider

    @property
    def system_prompt(self) -> Optional[str]:
        return self._system_prompt

    @system_prompt.setter
    def system_prompt(self, value: Optional[str]) -> None:
        self._system_prompt = value

    @property
    def history(self) -> list[dict[str, str]]:
        """Return a *copy* of the conversation history."""
        return copy.deepcopy(self._history)

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    def clear_memory(self) -> None:
        """Clear the conversation history."""
        self._history.clear()

    def add_message(self, role: str, content: str) -> None:
        """Manually append a message to the conversation history.

        Useful for injecting context (e.g. tool results, prior conversation
        turns) before calling :meth:`chat`.
        """
        self._history.append({"role": role, "content": content})

    def set_history(self, messages: list[dict[str, str]]) -> None:
        """Replace the entire conversation history."""
        self._history = copy.deepcopy(messages)

    def _set_system_prompt(self, system_prompt: str) -> None:
        """Set the system prompt for the conversation."""
        self._system_prompt = system_prompt
        # remove all messages with role "system"
        self._history = [msg for msg in self._history if msg["role"] != "system"]
        # add the new system prompt
        self._history.insert(0, {"role": "system", "content": system_prompt})

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def chat(
        self,
        message: str,
        *,
        role: str = "user",
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        save_to_memory: bool = True,
        retries: int = 0,
        retry_delay: float = 1.0,
        **api_kwargs: Any,
    ) -> LLMResponse:
        """Send a message and return the assistant's response.

        The message is appended to the internal history, the full conversation
        is sent to the model, and the assistant reply is also appended to the
        history (unless ``save_to_memory=False``).

        If the API call fails, the user message is **rolled back** from
        history so the conversation stays in a consistent state.  When
        ``retries > 0`` the call is retried with exponential back-off before
        giving up.

        Parameters
        ----------
        message : str
            The user (or other role) message to send.
        role : str
            Message role (default ``"user"``).
        system_prompt : str, optional
            Override the instance-level system prompt for this call only.
        temperature : float, optional
            Override the default temperature for this call.
        max_tokens : int, optional
            Override the default max_tokens for this call.
        save_to_memory : bool
            Whether to persist this exchange in the conversation history
            (default ``True``).
        retries : int
            Number of retries on failure (default ``0`` — no retries).
        retry_delay : float
            Initial delay in seconds between retries; doubles on each
            subsequent attempt (exponential back-off).
        **api_kwargs
            Additional keyword arguments forwarded directly to the underlying
            SDK ``create`` call (e.g. ``top_p``, ``stop``, ``tools``).
        """
        if save_to_memory:
            self._history.append({"role": role, "content": message})

        messages = self._history if save_to_memory else self._history + [{"role": role, "content": message}]
        sys = system_prompt or self._system_prompt
        temp = temperature if temperature is not None else self._default_temperature
        max_tok = max_tokens if max_tokens is not None else self._default_max_tokens

        last_error: Optional[Exception] = None
        delay = retry_delay
        for attempt in range(1 + retries):
            try:
                response = self._call(
                    messages, system_prompt=sys, temperature=temp,
                    max_tokens=max_tok, **api_kwargs,
                )
                if save_to_memory:
                    self._history.append({"role": "assistant", "content": response.text})
                return response
            except Exception as exc:
                last_error = exc
                if attempt < retries:
                    logger.warning(
                        "Chat attempt %d/%d failed (%s: %s), retrying in %.1fs …",
                        attempt + 1, 1 + retries, type(exc).__name__, exc, delay,
                    )
                    time.sleep(delay)
                    delay *= 2

        # All attempts failed — roll back the user message so history stays clean
        if save_to_memory:
            self._history.pop()
        raise last_error  # type: ignore[misc]

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **api_kwargs: Any,
    ) -> LLMResponse:
        """Stateless generation — send arbitrary messages *without* touching memory.

        This is useful when you want to make a one-off call with a custom
        message list and don't want to affect the ongoing conversation.
        """
        sys = system_prompt or self._system_prompt
        temp = temperature if temperature is not None else self._default_temperature
        max_tok = max_tokens if max_tokens is not None else self._default_max_tokens
        return self._call(messages, system_prompt=sys, temperature=temp, max_tokens=max_tok, **api_kwargs)

    async def agenerate(
        self,
        messages: list[dict[str, str]],
        *,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **api_kwargs: Any,
    ) -> LLMResponse:
        """Async counterpart of :meth:`generate`.

        Uses the provider's native async SDK (``AsyncOpenAI`` / ``AsyncAnthropic``)
        so many coroutines can share a single event loop and saturate a
        high-throughput backend (e.g. vLLM) from one process.
        """
        sys = system_prompt or self._system_prompt
        temp = temperature if temperature is not None else self._default_temperature
        max_tok = max_tokens if max_tokens is not None else self._default_max_tokens
        return await self._acall(messages, system_prompt=sys, temperature=temp, max_tokens=max_tok, **api_kwargs)

    @property
    def aclient(self) -> Any:
        """Lazily-constructed async SDK client (built on first use)."""
        if self._async_client is None:
            if self._provider == "anthropic":
                self._async_client = _build_async_anthropic_client(
                    api_key=self._api_key, base_url=self._base_url
                )
            else:
                self._async_client = _build_async_openai_client(
                    api_key=self._api_key, base_url=self._base_url
                )
        return self._async_client

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    def stream(
        self,
        message: str,
        *,
        role: str = "user",
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        save_to_memory: bool = True,
        **api_kwargs: Any,
    ) -> Generator[str, None, LLMResponse]:
        """Stream the assistant's response token by token.

        Yields text chunks as they arrive.  After the generator is exhausted,
        the full :class:`LLMResponse` is available via the generator's
        ``.value`` attribute (use ``resp = yield from client.stream(...)``
        in a wrapper, or simply iterate and concatenate).

        The completed assistant message is saved to memory if
        ``save_to_memory=True``.

        If the underlying stream raises mid-way, the user message is rolled
        back from history so the conversation stays consistent.
        """
        if save_to_memory:
            self._history.append({"role": role, "content": message})

        messages = self._history if save_to_memory else self._history + [{"role": role, "content": message}]
        sys = system_prompt or self._system_prompt
        temp = temperature if temperature is not None else self._default_temperature
        max_tok = max_tokens if max_tokens is not None else self._default_max_tokens

        full_text = ""
        try:
            if self._provider == "anthropic":
                full_text = yield from self._stream_anthropic(messages, sys, temp, max_tok, **api_kwargs)
            else:
                full_text = yield from self._stream_openai(messages, sys, temp, max_tok, **api_kwargs)
        except Exception:
            if save_to_memory:
                self._history.pop()
            raise

        if save_to_memory:
            self._history.append({"role": "assistant", "content": full_text})

        return LLMResponse(text=full_text, model=self.model, provider=self._provider)

    # ------------------------------------------------------------------
    # Internal dispatch
    # ------------------------------------------------------------------

    def _call(
        self,
        messages: list[dict[str, str]],
        *,
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **api_kwargs: Any,
    ) -> LLMResponse:
        if self._provider == "anthropic":
            return self._call_anthropic(messages, system_prompt, temperature, max_tokens, **api_kwargs)
        return self._call_openai(messages, system_prompt, temperature, max_tokens, **api_kwargs)

    async def _acall(
        self,
        messages: list[dict[str, str]],
        *,
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **api_kwargs: Any,
    ) -> LLMResponse:
        if self._provider == "anthropic":
            return await self._acall_anthropic(messages, system_prompt, temperature, max_tokens, **api_kwargs)
        return await self._acall_openai(messages, system_prompt, temperature, max_tokens, **api_kwargs)

    # ---- Anthropic ----

    def _call_anthropic(
        self,
        messages: list[dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **api_kwargs: Any,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if system_prompt:
            kwargs["system"] = system_prompt
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = 4096  # Anthropic requires max_tokens
        kwargs.update(api_kwargs)

        resp = self._client.messages.create(**kwargs)

        text = resp.content[0].text if resp.content else ""
        usage = {}
        if hasattr(resp, "usage") and resp.usage:
            usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}

        return LLMResponse(
            text=text,
            raw=resp,
            model=resp.model,
            provider="anthropic",
            usage=usage,
            stop_reason=resp.stop_reason,
        )

    async def _acall_anthropic(
        self,
        messages: list[dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **api_kwargs: Any,
    ) -> LLMResponse:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if system_prompt:
            kwargs["system"] = system_prompt
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = 4096
        kwargs.update(api_kwargs)

        resp = await self.aclient.messages.create(**kwargs)

        text = resp.content[0].text if resp.content else ""
        usage = {}
        if hasattr(resp, "usage") and resp.usage:
            usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}

        return LLMResponse(
            text=text,
            raw=resp,
            model=resp.model,
            provider="anthropic",
            usage=usage,
            stop_reason=resp.stop_reason,
        )

    def _stream_anthropic(
        self,
        messages: list[dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **api_kwargs: Any,
    ) -> Generator[str, None, str]:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
        if system_prompt:
            kwargs["system"] = system_prompt
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        else:
            kwargs["max_tokens"] = 4096
        kwargs.update(api_kwargs)

        full_text = ""
        with self._client.messages.stream(**kwargs) as stream:
            for text_chunk in stream.text_stream:
                full_text += text_chunk
                yield text_chunk
        return full_text

    # ---- OpenAI ----

    def _call_openai(
        self,
        messages: list[dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **api_kwargs: Any,
    ) -> LLMResponse:
        full_messages = self._build_openai_messages(messages, system_prompt)
        kwargs: dict[str, Any] = {"model": self.model, "messages": full_messages}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        kwargs.update(api_kwargs)

        resp = self._client.chat.completions.create(**kwargs)

        choice = resp.choices[0]
        text = choice.message.content or ""
        # vLLM exposes thinking/reasoning in reasoning_content for models like Qwen3
        thinking = getattr(choice.message, "reasoning_content", None) or ""
        usage = {}
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }

        return LLMResponse(
            text=text,
            thinking=thinking,
            raw=resp,
            model=resp.model or self.model,
            provider="openai",
            usage=usage,
            stop_reason=choice.finish_reason,
        )

    async def _acall_openai(
        self,
        messages: list[dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **api_kwargs: Any,
    ) -> LLMResponse:
        full_messages = self._build_openai_messages(messages, system_prompt)
        kwargs: dict[str, Any] = {"model": self.model, "messages": full_messages}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        kwargs.update(api_kwargs)

        resp = await self.aclient.chat.completions.create(**kwargs)

        choice = resp.choices[0]
        text = choice.message.content or ""
        thinking = getattr(choice.message, "reasoning_content", None) or ""
        usage = {}
        if resp.usage:
            usage = {
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens,
            }

        return LLMResponse(
            text=text,
            thinking=thinking,
            raw=resp,
            model=resp.model or self.model,
            provider="openai",
            usage=usage,
            stop_reason=choice.finish_reason,
        )

    def _stream_openai(
        self,
        messages: list[dict[str, str]],
        system_prompt: Optional[str],
        temperature: Optional[float],
        max_tokens: Optional[int],
        **api_kwargs: Any,
    ) -> Generator[str, None, str]:
        full_messages = self._build_openai_messages(messages, system_prompt)
        kwargs: dict[str, Any] = {"model": self.model, "messages": full_messages, "stream": True}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        kwargs.update(api_kwargs)

        full_text = ""
        for chunk in self._client.chat.completions.create(**kwargs):
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                full_text += delta.content
                yield delta.content
        return full_text

    @staticmethod
    def _build_openai_messages(
        messages: list[dict[str, str]],
        system_prompt: Optional[str],
    ) -> list[dict[str, str]]:
        """Prepend system prompt for OpenAI-style APIs."""
        out: list[dict[str, str]] = []
        if system_prompt:
            out.append({"role": "system", "content": system_prompt})
        out.extend(messages)
        return out

    # ------------------------------------------------------------------
    # Convenience / dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        mem = len(self._history)
        sys = "yes" if self._system_prompt else "no"
        return f"InferenceClient(model={self.model!r}, provider={self._provider!r}, history={mem}, system_prompt={sys})"
