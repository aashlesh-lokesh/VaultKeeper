"""OpenAI-compatible chat client with one retry policy and ordered provider fallback (D18).

Profiles come from an environment mapping (os.environ by default, or one injected by the caller;
loading .env is the CLI entry point's job, step 13):

  LLM_PROVIDER=groq            the primary profile (required)
  LLM_FALLBACK=gemini,ollama   backups, tried in this order (optional)
  <NAME>_BASE_URL / <NAME>_API_KEY / <NAME>_MODEL   one profile; each uses ONLY its own key
  ollama (optional): OLLAMA_BASE_URL + "/v1", OLLAMA_CHAT_MODEL, no key needed

`await LLMClient(...).chat(messages, tools)` returns a ChatResult that says which provider and model
answered. Errors and log lines never contain API keys, request contents or provider response bodies.
"""

from __future__ import annotations

import logging
import math
import os
import random
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit

import anyio
import httpx2
import openai
from openai import AsyncOpenAI, Omit

from vaultkeeper.common.config import LLMSettings
from vaultkeeper.common.errors import VaultError

log = logging.getLogger("vaultkeeper.llm")

LLM_CONFIG = "LLM_CONFIG"  # the primary profile is missing or incomplete
LLM_REQUEST_INVALID = "LLM_REQUEST_INVALID"  # 400/422: our request is wrong; no other provider will fix it
LLM_UNAVAILABLE = "LLM_UNAVAILABLE"  # every configured provider failed

OLLAMA = "ollama"
OLLAMA_PLACEHOLDER_KEY = "ollama"  # Ollama ignores the key, but the SDK requires one
RETRYABLE_STATUS = frozenset({408, 409, 429})
INVALID_REQUEST_STATUS = frozenset({400, 422})
_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class ProviderProfile:
    name: str
    base_url: str
    model: str
    api_key: str = field(repr=False)  # never printed


@dataclass(frozen=True)
class ProviderFailure:
    """Why one provider did not answer. Contains no key, request content or response body."""

    provider: str
    model: str
    reason: str  # e.g. "rate limited (HTTP 429) after 5 attempt(s)"
    attempts: int


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # the raw JSON text exactly as the model sent it (the caller parses it)


@dataclass(frozen=True)
class ChatResult:
    provider: str
    model: str
    content: str | None
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str | None
    failures: tuple[ProviderFailure, ...] = ()  # providers that failed before this one answered

    @property
    def used_fallback(self) -> bool:
        return bool(self.failures)

    def message(self) -> dict[str, Any]:
        """The assistant message to append to the conversation, preserving tool-call ids, names and
        arguments so the tool results can reference them."""
        message: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return message


class LLMUnavailable(VaultError):
    def __init__(self, failures: Sequence[ProviderFailure]):
        detail = "; ".join(f"{f.provider} ({f.model}): {f.reason}" for f in failures)
        super().__init__(LLM_UNAVAILABLE, f"no LLM provider answered: {detail}")
        self.failures = tuple(failures)


class LLMRequestInvalid(VaultError):
    def __init__(self, provider: str, model: str, status: int):
        super().__init__(
            LLM_REQUEST_INVALID,
            f"{provider} ({model}) rejected the request as invalid (HTTP {status}); "
            "not retried and not sent to other providers",
        )
        self.provider, self.model, self.status = provider, model, status


# -- configuration ------------------------------------------------------------------------------------


def _get(env: Mapping[str, str], key: str) -> str:
    value = env.get(key)
    return value.strip() if isinstance(value, str) else ""


def url_problem(url: str) -> str | None:
    """Why `url` is not an acceptable provider endpoint, or None. The message never repeats the URL
    (it could hold credentials)."""
    if any(ord(c) < 33 or ord(c) == 127 for c in url):
        return "contains spaces or control characters"
    try:
        parts = urlsplit(url)
        parts.port  # raises ValueError for a bad port
    except ValueError:
        return "is not a valid URL"
    if parts.scheme not in ("http", "https"):
        return "must start with http:// or https://"
    if "@" in parts.netloc or parts.username is not None or parts.password is not None:
        return "must not contain embedded credentials (put the key in the _API_KEY variable)"
    if not parts.hostname:
        return "has no host"
    if parts.query or parts.fragment:
        return "must not contain a query string or fragment"
    try:
        httpx2.URL(url)  # the parser the SDK's transport will use (IDNA hosts, ports, ...)
    except Exception:  # InvalidURL and friends; their messages quote the URL, so never reuse them
        return "is not a valid URL for the HTTP client"
    return None


def _profile(name: str, env: Mapping[str, str]) -> tuple[ProviderProfile | None, list[str]]:
    """Build one profile, or return what is wrong with it: missing variable names, or a sanitized
    reason for a malformed URL (never the values themselves)."""
    prefix = name.upper()
    if name.lower() == OLLAMA:
        base, model = _get(env, "OLLAMA_BASE_URL"), _get(env, "OLLAMA_CHAT_MODEL")
        missing = [k for k, v in (("OLLAMA_BASE_URL", base), ("OLLAMA_CHAT_MODEL", model)) if not v]
        if missing:
            return None, missing
        problem = url_problem(base)
        if problem:
            return None, [f"OLLAMA_BASE_URL {problem}"]
        base = base.rstrip("/")
        if not base.endswith("/v1"):
            base += "/v1"  # the documented convention: the OpenAI-compatible API lives under /v1
        key = _get(env, "OLLAMA_API_KEY") or OLLAMA_PLACEHOLDER_KEY
        return ProviderProfile(OLLAMA, base, model, key), []
    values = {suffix: _get(env, f"{prefix}_{suffix}") for suffix in ("BASE_URL", "API_KEY", "MODEL")}
    missing = [f"{prefix}_{suffix}" for suffix, value in values.items() if not value]
    if missing:
        return None, missing
    problem = url_problem(values["BASE_URL"])
    if problem:
        return None, [f"{prefix}_BASE_URL {problem}"]
    return ProviderProfile(name.lower(), values["BASE_URL"], values["MODEL"], values["API_KEY"]), []


def _describe(problems: list[str], *, missing_suffix: str = "") -> str:
    """Missing variables are bare names; malformed ones carry their reason (contains a space)."""
    missing = [p for p in problems if " " not in p]
    malformed = [p for p in problems if " " in p]
    parts = []
    if missing:
        parts.append(f"set {', '.join(missing)}" if not missing_suffix else f"{', '.join(missing)}{missing_suffix}")
    parts.extend(malformed)
    return "; ".join(parts)


def load_profiles(env: Mapping[str, str]) -> tuple[list[ProviderProfile], list[tuple[str, str]]]:
    """(usable profiles in order: primary first, then backups), (skipped backups with a reason).

    An incomplete PRIMARY is an error (LLM_CONFIG). An incomplete BACKUP is skipped and reported, so a
    blank backup key never stops a correctly configured primary."""
    primary = _get(env, "LLM_PROVIDER")
    if not primary:
        raise VaultError(LLM_CONFIG, "LLM_PROVIDER is not set; it names the primary provider profile (see .env.example)")
    if not _NAME.match(primary):
        raise VaultError(LLM_CONFIG, "LLM_PROVIDER must be a profile name made of letters, digits and underscores")
    profile, problems = _profile(primary, env)
    if profile is None:
        raise VaultError(LLM_CONFIG, f"the primary provider '{primary.lower()}' is not usable: {_describe(problems)}")
    profiles, skipped = [profile], []
    seen = {profile.name}
    for raw in _get(env, "LLM_FALLBACK").split(","):
        name = raw.strip().lower()
        if not name or name in seen:
            continue
        seen.add(name)
        if not _NAME.match(name):
            skipped.append((name, "not a valid profile name"))
            continue
        backup, problems = _profile(name, env)
        if backup is None:
            skipped.append((name, _describe(problems, missing_suffix=" not set")))
            continue
        profiles.append(backup)
    return profiles, skipped


# -- the client ------------------------------------------------------------------------------------------


def _default_jitter(delay: float) -> float:
    return random.uniform(0, delay * 0.25)


class LLMClient:
    """Async chat client for step 13's MCP loop. One SDK client per profile, SDK retries disabled:
    this class owns the only retry policy."""

    def __init__(
        self,
        settings: LLMSettings,
        env: Mapping[str, str] | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = anyio.sleep,
        jitter: Callable[[float], float] = _default_jitter,
        http_client_factory: Callable[[ProviderProfile], httpx2.AsyncClient] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.settings = settings
        self.profiles, self.skipped_backups = load_profiles(os.environ if env is None else env)
        self._sleep = sleep
        self._jitter = jitter
        self._clock = clock
        self._clients = {}
        usable: list[ProviderProfile] = []
        for p in self.profiles:
            try:
                self._clients[p.name] = self._build(p, http_client_factory)
            except Exception as exc:  # e.g. the SDK rejects a URL our checks accepted: never reuse its text
                if p is self.profiles[0]:
                    raise VaultError(LLM_CONFIG, f"the primary provider '{p.name}' could not be set up ({type(exc).__name__}); check its _BASE_URL") from None
                self.skipped_backups.append((p.name, f"could not be set up ({type(exc).__name__})"))
                continue
            usable.append(p)
        self.profiles = usable

    def _build(self, p: ProviderProfile, http_client_factory: Callable[[ProviderProfile], httpx2.AsyncClient] | None) -> AsyncOpenAI:
        http = http_client_factory(p) if http_client_factory else openai.DefaultAsyncHttpxClient()
        # The SDK's default HTTP client FOLLOWS redirects (verified): a 307 would resend the prompt to
        # whatever host the provider names. Requests must stay on the configured endpoint.
        http.follow_redirects = False
        return AsyncOpenAI(
            api_key=p.api_key,  # this profile's own key only
            base_url=p.base_url,
            timeout=self.settings.request_timeout_seconds,
            max_retries=0,  # ONE retry policy: ours
            # The SDK would otherwise add OpenAI-Organization / OpenAI-Project from OPENAI_ORG_ID /
            # OPENAI_PROJECT_ID to requests for EVERY provider (verified). Strip them.
            default_headers={"OpenAI-Organization": Omit(), "OpenAI-Project": Omit()},
            http_client=http,
        )

    @property
    def primary(self) -> ProviderProfile:
        return self.profiles[0]

    async def aclose(self) -> None:
        for client in self._clients.values():
            await client.close()

    async def __aenter__(self) -> LLMClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def chat(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        *,
        tool_choice: str | Mapping[str, Any] | None = None,
    ) -> ChatResult:
        """Ask the primary, then each backup in order, until one answers. Each provider gets one
        attempt plus `max_retries` retries for transient failures."""
        request: dict[str, Any] = {"messages": list(messages)}
        if tools:
            request["tools"] = list(tools)
            if tool_choice is not None:
                request["tool_choice"] = tool_choice
        failures: list[ProviderFailure] = []
        for profile in self.profiles:
            outcome = await self._ask(profile, request)
            if isinstance(outcome, ProviderFailure):
                failures.append(outcome)
                log.warning("LLM provider %s (%s) failed: %s; trying the next one", profile.name, profile.model, outcome.reason)
                continue
            return ChatResult(provider=profile.name, failures=tuple(failures), **outcome)
        raise LLMUnavailable(failures)

    async def _ask(self, profile: ProviderProfile, request: dict[str, Any]) -> Any:
        client = self._clients[profile.name]
        attempts = 1 + self.settings.max_retries  # max_retries = retries AFTER the first attempt
        for attempt in range(1, attempts + 1):
            try:
                # The raw form keeps sending (where caller-side errors such as a bad argument are
                # raised, unchanged) apart from decoding the provider's body (parsed below).
                raw = await client.chat.completions.with_raw_response.create(model=profile.model, **request)
            except openai.APIStatusError as exc:
                status = exc.status_code
                if status in INVALID_REQUEST_STATUS:
                    raise LLMRequestInvalid(profile.name, profile.model, status) from None
                if status in (401, 403):
                    return ProviderFailure(profile.name, profile.model, f"authentication failed (HTTP {status}); not retried", attempt)
                if 300 <= status < 400:
                    return ProviderFailure(profile.name, profile.model, f"redirected (HTTP {status}); redirects are not followed", attempt)
                if not (status in RETRYABLE_STATUS or status >= 500):
                    return ProviderFailure(profile.name, profile.model, f"request refused (HTTP {status}); not retried", attempt)
                reason = f"{'rate limited' if status == 429 else 'temporary server error'} (HTTP {status})"
                retry_after = _retry_after(exc, self._clock)
            except openai.APITimeoutError:  # (a subclass of APIConnectionError: must come first)
                reason, retry_after = "timed out", None
            except openai.APIConnectionError:
                reason, retry_after = "connection failed", None
            except openai.APIError as exc:
                # e.g. a response the SDK cannot parse. str(exc) may quote the body: report the class only.
                return ProviderFailure(profile.name, profile.model, f"unexpected API error ({type(exc).__name__}); not retried", attempt)
            else:
                # The response-parsing boundary: everything raised here comes from the provider's
                # bytes. A truncated body or invalid UTF-8 (JSONDecodeError / UnicodeDecodeError),
                # an integer over Python's 4,300-digit limit (plain ValueError) and absurd nesting
                # (RecursionError) are all malformed responses. Their text quotes the body: report
                # the kind only.
                try:
                    response = raw.parse()
                except (ValueError, RecursionError) as exc:
                    return ProviderFailure(profile.name, profile.model, f"unexpected response (malformed JSON body: {type(exc).__name__}); not retried", attempt)
                # The SDK parses leniently: a non-JSON body comes back as a plain string, and a JSON
                # body with a wrong shape as partly-filled objects (verified). Only a completion that
                # passes every check counts as success.
                parsed = _parse(response, profile)
                if isinstance(parsed, str):
                    return ProviderFailure(profile.name, profile.model, f"unexpected response ({parsed}); not retried", attempt)
                return parsed
            if attempt == attempts:
                return ProviderFailure(profile.name, profile.model, f"{reason} after {attempt} attempt(s)", attempt)
            delay = self._delay(attempt, retry_after)
            if delay is None:  # Retry-After beyond the cap (e.g. quota exhausted): move on now
                return ProviderFailure(profile.name, profile.model, f"{reason}; asked to wait {retry_after:.0f}s, over the {self.settings.backoff_max_seconds:g}s cap", attempt)
            log.info("LLM provider %s: %s; retry %d/%d in %.2fs", profile.name, reason, attempt, attempts - 1, delay)
            await self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _delay(self, attempt: int, retry_after: float | None) -> float | None:
        """Capped exponential backoff: base * 2^(attempt-1), plus jitter, never above the cap. A
        Retry-After within the cap is honored; one beyond it means: do not wait for this provider.
        The doubling stops exactly where it first reaches the cap: the exponent is bounded by
        ceil(log2(cap / base)), computed with logarithms and applied with ldexp, so it neither
        overflows for a huge max_retries nor flattens early for a tiny base."""
        cap = self.settings.backoff_max_seconds
        if retry_after is not None:
            return None if retry_after > cap else retry_after
        base = self.settings.backoff_base_seconds
        if cap <= 0 or base <= 0:
            return max(0.0, min(base, cap))
        needed = max(0, math.ceil(math.log2(cap) - math.log2(base)))  # doublings to reach the cap
        exponent = attempt - 1
        if exponent >= needed:
            delay = cap  # saturated: never compute base * 2^needed, which may not be representable
        else:
            try:
                delay = min(math.ldexp(base, exponent), cap)
            except OverflowError:  # pragma: no cover - below the cap this is representable
                delay = cap
        return min(delay + self._jitter(delay), cap)  # delay + jitter may be inf: still the cap


def _retry_after(exc: openai.APIStatusError, clock: Callable[[], datetime]) -> float | None:
    """Seconds to wait from a Retry-After header: a number of seconds or an HTTP-date (RFC 9110).
    Infinity counts as 'beyond any cap'; anything unreadable means: use our own backoff."""
    try:
        value = exc.response.headers.get("retry-after")
    except AttributeError:
        return None
    if value is None:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            if when is None:
                return None
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            seconds = (when - clock()).total_seconds()
        except (TypeError, ValueError, IndexError, OverflowError):
            # OverflowError: an out-of-range date or offset (e.g. "+9999999999999999") is just
            # another malformed header, so our own backoff applies.
            return None
    if math.isnan(seconds):
        return None
    return max(0.0, seconds)  # inf stays inf: beyond the cap


def _parse(response: Any, profile: ProviderProfile) -> dict[str, Any] | str:
    """The fields of a valid completion, or the (sanitized) reason it is invalid. Values come from
    the provider, so every field is type-checked; nothing from the response is put in the reason."""
    choices = getattr(response, "choices", None)
    if not isinstance(choices, list) or not choices:
        return "not a chat completion"
    choice = choices[0]
    if isinstance(choice, (str, bytes, int, float, list, dict)) or choice is None:
        return "the first choice is not an object"
    message = getattr(choice, "message", None)
    if message is None or isinstance(message, (str, bytes, int, float, list, dict)):
        return "the first choice has no message"
    content = getattr(message, "content", None)
    if content is not None and not isinstance(content, str):
        return "the message content is not text"
    raw_calls = getattr(message, "tool_calls", None)
    if raw_calls is not None and not isinstance(raw_calls, list):
        return "tool_calls is not a list"
    calls: list[ToolCall] = []
    for raw in raw_calls or ():
        call_id = getattr(raw, "id", None)
        function = getattr(raw, "function", None)
        name = getattr(function, "name", None)
        arguments = getattr(function, "arguments", None)
        if not (isinstance(call_id, str) and call_id.strip()):
            return "a tool call has no id"
        if getattr(raw, "type", "function") != "function" or function is None:
            return "a tool call is not a function call"
        if not (isinstance(name, str) and name.strip()):
            return "a tool call has no function name"
        if not isinstance(arguments, str):
            return "a tool call's arguments are not a string"
        if any(existing.id == call_id for existing in calls):
            return "two tool calls share one id"  # results are matched to calls by id
        calls.append(ToolCall(id=call_id, name=name, arguments=arguments))  # verbatim, even invalid JSON
    if content is None and not calls:
        return "the message has neither content nor tool calls"
    finish = getattr(choice, "finish_reason", None)
    model = getattr(response, "model", None)
    return {
        "model": model if isinstance(model, str) and model.strip() else profile.model,
        "content": content,
        "tool_calls": tuple(calls),
        "finish_reason": finish if isinstance(finish, str) else None,
    }
