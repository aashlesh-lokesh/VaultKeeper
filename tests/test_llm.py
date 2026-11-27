"""LLM client (step 12): profiles, chat and tool calls, retries, backoff, fallback, isolation.

No network: every provider is an httpx2.MockTransport, waits are recorded instead of slept, and
every key is fake. The real .env is never read.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from typing import Any

import pytest

pytest.importorskip("openai", reason="the OpenAI SDK is not installed in this environment")
httpx2 = pytest.importorskip("httpx2", reason="httpx2 is not installed in this environment")

from vaultkeeper.agent import llm  # noqa: E402
from vaultkeeper.agent.llm import LLMClient, LLMRequestInvalid, LLMUnavailable, load_profiles  # noqa: E402
from vaultkeeper.common.config import LLMSettings  # noqa: E402
from vaultkeeper.common.errors import VaultError  # noqa: E402

pytestmark = pytest.mark.anyio

FAKE_KEYS = {"groq": "gsk-FAKE-groq-0001", "gemini": "AIza-FAKE-gemini-0002"}
SECRET_PROMPT = "my-private-prompt-text"
SECRET_BODY = "provider-body-SECRET"

ENV = {
    "LLM_PROVIDER": "groq",
    "LLM_FALLBACK": "gemini,ollama",
    "GROQ_BASE_URL": "https://groq.test/openai/v1",
    "GROQ_API_KEY": FAKE_KEYS["groq"],
    "GROQ_MODEL": "openai/gpt-oss-20b",
    "GEMINI_BASE_URL": "https://gemini.test/v1beta/openai/",
    "GEMINI_API_KEY": FAKE_KEYS["gemini"],
    "GEMINI_MODEL": "gemini-2.5-flash",
    "OLLAMA_BASE_URL": "http://localhost:11434",
    "OLLAMA_CHAT_MODEL": "llama3.2:3b",
}
MESSAGES = [{"role": "user", "content": SECRET_PROMPT}]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def completion(model: str, *, content: str | None = "hello", tool_calls: list | None = None, finish: str = "stop") -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def error(status: int, headers: dict | None = None) -> httpx2.Response:
    return httpx2.Response(status, json={"error": {"message": SECRET_BODY, "type": "x"}}, headers=headers or {})


class Providers:
    """Scripted mock providers. `script[name]` is a list of responses (or exceptions) served in
    order; the last one repeats. Every request is recorded with its provider."""

    def __init__(self, **script: list):
        self.script = script
        self.requests: list[tuple[str, httpx2.Request, dict]] = []

    def factory(self, profile: llm.ProviderProfile) -> httpx2.AsyncClient:
        def handler(request: httpx2.Request) -> httpx2.Response:
            self.requests.append((profile.name, request, json.loads(request.content)))
            queue = self.script.get(profile.name) or [error(500)]
            item = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(item, BaseException):
                raise item
            return item if isinstance(item, httpx2.Response) else httpx2.Response(200, json=item)

        return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))

    def count(self, name: str) -> int:
        return sum(1 for n, _, _ in self.requests if n == name)

    def order(self) -> list[str]:
        out: list[str] = []
        for name, _, _ in self.requests:
            if not out or out[-1] != name:
                out.append(name)
        return out


class Waits:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def client(providers: Providers, *, env: dict | None = None, settings: LLMSettings | None = None,
           jitter: Callable[[float], float] = lambda d: 0.0, waits: Waits | None = None) -> tuple[LLMClient, Waits]:
    waits = waits or Waits()
    settings = settings or LLMSettings(max_retries=2, backoff_base_seconds=1.0, backoff_max_seconds=20.0, request_timeout_seconds=7.0)
    return LLMClient(settings, env or ENV, sleep=waits, jitter=jitter, http_client_factory=providers.factory), waits


def code_of(exc_info) -> str:
    return exc_info.value.code


# --- profiles -------------------------------------------------------------------------------------


def test_profiles_follow_the_env_contract():
    profiles, skipped = load_profiles(ENV)
    assert [(p.name, p.base_url, p.model) for p in profiles] == [
        ("groq", "https://groq.test/openai/v1", "openai/gpt-oss-20b"),
        ("gemini", "https://gemini.test/v1beta/openai/", "gemini-2.5-flash"),
        ("ollama", "http://localhost:11434/v1", "llama3.2:3b"),  # the documented /v1 convention
    ]
    assert [p.api_key for p in profiles] == [FAKE_KEYS["groq"], FAKE_KEYS["gemini"], llm.OLLAMA_PLACEHOLDER_KEY]
    assert skipped == []
    assert FAKE_KEYS["groq"] not in repr(profiles)  # keys are not part of the repr


def test_blank_backup_key_is_skipped_and_the_primary_still_works():
    env = {**ENV, "GEMINI_API_KEY": "", "LLM_FALLBACK": "gemini"}  # exactly as in .env.example
    profiles, skipped = load_profiles(env)
    assert [p.name for p in profiles] == ["groq"]
    assert skipped == [("gemini", "GEMINI_API_KEY not set")]


def test_fallback_list_is_ordered_deduplicated_and_excludes_the_primary():
    env = {**ENV, "LLM_FALLBACK": " Ollama , gemini,groq,, ollama ,bad-name"}
    profiles, skipped = load_profiles(env)
    assert [p.name for p in profiles] == ["groq", "ollama", "gemini"]
    assert skipped == [("bad-name", "not a valid profile name")]


def test_ollama_options():
    env = {"LLM_PROVIDER": "ollama", "OLLAMA_BASE_URL": "http://box:11434/v1/", "OLLAMA_CHAT_MODEL": "m", "OLLAMA_API_KEY": "k-local"}
    (profile,), _ = load_profiles(env)
    assert profile.base_url == "http://box:11434/v1" and profile.api_key == "k-local"  # /v1 not doubled


@pytest.mark.parametrize(
    "env, fragment",
    [
        ({}, "LLM_PROVIDER is not set"),
        ({"LLM_PROVIDER": "  "}, "LLM_PROVIDER is not set"),
        ({"LLM_PROVIDER": "gr oq"}, "letters, digits and underscores"),
        ({**ENV, "GROQ_API_KEY": ""}, "set GROQ_API_KEY"),
        ({"LLM_PROVIDER": "groq", "GROQ_API_KEY": FAKE_KEYS["groq"]}, "set GROQ_BASE_URL, GROQ_MODEL"),
        ({"LLM_PROVIDER": "ollama"}, "set OLLAMA_BASE_URL, OLLAMA_CHAT_MODEL"),
    ],
)
def test_incomplete_primary_is_a_config_error_naming_variables_not_values(env, fragment):
    with pytest.raises(VaultError) as info:
        load_profiles(env)
    assert info.value.code == llm.LLM_CONFIG and fragment in info.value.message
    assert all(key not in info.value.message for key in FAKE_KEYS.values())


async def test_reads_os_environ_when_no_mapping_is_given(monkeypatch):
    for key in list(ENV):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_BASE_URL", "https://groq.test/v1")
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEYS["groq"])
    monkeypatch.setenv("GROQ_MODEL", "m")
    client_ = LLMClient(LLMSettings())
    assert [p.name for p in client_.profiles] == ["groq"]
    await client_.aclose()


async def test_sdk_retries_are_disabled_and_the_timeout_is_applied():
    providers = Providers(groq=[completion("m")])
    c, _ = client(providers)
    for sdk in c._clients.values():
        assert sdk.max_retries == 0  # ONE retry policy: ours
        assert sdk.timeout == 7.0
    await c.aclose()


# --- chat and tool calls -------------------------------------------------------------------------------


async def test_plain_chat():
    providers = Providers(groq=[completion("openai/gpt-oss-20b-0906", content="Hi there")])
    c, waits = client(providers)
    result = await c.chat(MESSAGES)
    assert (result.provider, result.model, result.content) == ("groq", "openai/gpt-oss-20b-0906", "Hi there")
    assert result.tool_calls == () and result.finish_reason == "stop" and result.used_fallback is False
    assert result.message() == {"role": "assistant", "content": "Hi there"}
    (_, request, body), = providers.requests
    assert str(request.url) == "https://groq.test/openai/v1/chat/completions"
    assert body == {"model": "openai/gpt-oss-20b", "messages": MESSAGES}  # no tools key when none given
    assert waits.calls == []
    await c.aclose()


async def test_tool_calls_keep_ids_names_and_arguments():
    calls = [
        {"id": "call_abc", "type": "function", "function": {"name": "list_directory", "arguments": '{"path": "Docs"}'}},
        {"id": "call_def", "type": "function", "function": {"name": "propose_batch", "arguments": '{"operations": [{"op": "mkdir", "dst": "A"}]}'}},
    ]
    providers = Providers(groq=[completion("m", content=None, tool_calls=calls, finish="tool_calls")])
    tools = [{"type": "function", "function": {"name": "list_directory", "description": "d", "parameters": {"type": "object"}}}]
    c, _ = client(providers)
    result = await c.chat(MESSAGES, tools, tool_choice="auto")
    assert [(t.id, t.name, t.arguments) for t in result.tool_calls] == [
        ("call_abc", "list_directory", '{"path": "Docs"}'),
        ("call_def", "propose_batch", '{"operations": [{"op": "mkdir", "dst": "A"}]}'),  # raw text, untouched
    ]
    assert result.finish_reason == "tool_calls" and result.content is None
    assert result.message() == {"role": "assistant", "content": None, "tool_calls": calls}  # ready for history
    body = providers.requests[0][2]
    assert body["tools"] == tools and body["tool_choice"] == "auto"
    await c.aclose()


# --- retries and backoff -------------------------------------------------------------------------------


async def test_transient_errors_are_retried_with_exponential_backoff():
    providers = Providers(groq=[error(429), error(503), completion("m")])
    c, waits = client(providers)
    result = await c.chat(MESSAGES)
    assert result.provider == "groq" and providers.count("groq") == 3
    assert waits.calls == [1.0, 2.0]  # base * 2^(n-1), no jitter
    await c.aclose()


async def test_max_retries_counts_retries_after_the_first_attempt():
    providers = Providers(groq=[error(500)], gemini=[completion("g")])
    c, waits = client(providers, settings=LLMSettings(max_retries=3, backoff_base_seconds=0.5, backoff_max_seconds=20))
    result = await c.chat(MESSAGES)
    assert providers.count("groq") == 4  # 1 attempt + 3 retries
    assert waits.calls == [0.5, 1.0, 2.0]  # no wait after the final attempt
    assert result.provider == "gemini" and result.failures[0].attempts == 4


async def test_zero_retries_means_one_attempt():
    providers = Providers(groq=[error(502)], gemini=[completion("g")])
    c, waits = client(providers, settings=LLMSettings(max_retries=0))
    await c.chat(MESSAGES)
    assert providers.count("groq") == 1 and waits.calls == []


async def test_backoff_is_capped_including_jitter():
    providers = Providers(groq=[error(500)], gemini=[completion("g")])
    settings = LLMSettings(max_retries=6, backoff_base_seconds=1.0, backoff_max_seconds=5.0)
    c, waits = client(providers, settings=settings)
    await c.chat(MESSAGES)
    assert waits.calls == [1.0, 2.0, 4.0, 5.0, 5.0, 5.0]
    huge = Providers(groq=[error(500)], gemini=[completion("g")])
    c2, waits2 = client(huge, settings=settings, jitter=lambda d: 1000.0)
    await c2.chat(MESSAGES)
    assert waits2.calls == [5.0] * 6  # jitter never pushes a wait past the cap


async def test_default_jitter_stays_within_a_quarter_of_the_delay():
    assert all(0 <= llm._default_jitter(4.0) <= 1.0 for _ in range(200))


async def test_retry_after_is_honored_within_the_cap_and_skips_beyond_it():
    providers = Providers(groq=[error(429, {"retry-after": "3"}), completion("m")])
    c, waits = client(providers)
    assert (await c.chat(MESSAGES)).provider == "groq" and waits.calls == [3.0]
    quota = Providers(groq=[error(429, {"retry-after": "3600"})], gemini=[completion("g")])
    c2, waits2 = client(quota)
    result = await c2.chat(MESSAGES)
    assert result.provider == "gemini" and quota.count("groq") == 1 and waits2.calls == []  # no 1-hour wait
    assert "over the 20s cap" in result.failures[0].reason


@pytest.mark.parametrize(
    "failure, reason",
    [(httpx2.ReadTimeout("slow"), "timed out"), (httpx2.ConnectError("refused"), "connection failed"),
     (error(408), "HTTP 408"), (error(409), "HTTP 409"), (error(504), "HTTP 504")],
)
async def test_timeouts_connection_failures_and_temporary_statuses_are_retried(failure, reason):
    providers = Providers(groq=[failure, failure, completion("m")])
    c, waits = client(providers)
    assert (await c.chat(MESSAGES)).provider == "groq"
    assert providers.count("groq") == 3 and len(waits.calls) == 2


# --- fallback --------------------------------------------------------------------------------------------


async def test_fallback_order_and_reported_failures():
    providers = Providers(groq=[error(503)], gemini=[error(401)], ollama=[completion("llama3.2:3b", content="local")])
    c, waits = client(providers)
    result = await c.chat(MESSAGES)
    assert providers.order() == ["groq", "gemini", "ollama"]
    assert providers.count("groq") == 3 and providers.count("gemini") == 1  # auth errors are not retried
    assert (result.provider, result.model, result.content) == ("ollama", "llama3.2:3b", "local")
    assert result.used_fallback is True
    assert [(f.provider, f.reason) for f in result.failures] == [
        ("groq", "temporary server error (HTTP 503) after 3 attempt(s)"),
        ("gemini", "authentication failed (HTTP 401); not retried"),
    ]
    assert waits.calls == [1.0, 2.0]


async def test_each_call_starts_again_at_the_primary():
    providers = Providers(groq=[error(500), error(500), error(500), completion("m")], gemini=[completion("g")])
    c, _ = client(providers)
    assert (await c.chat(MESSAGES)).provider == "gemini"
    assert (await c.chat(MESSAGES)).provider == "groq"  # no sticky state


@pytest.mark.parametrize("status", [403, 404])
async def test_other_refusals_move_on_without_retrying(status):
    providers = Providers(groq=[error(status)], gemini=[completion("g")])
    c, waits = client(providers)
    assert (await c.chat(MESSAGES)).provider == "gemini"
    assert providers.count("groq") == 1 and waits.calls == []


@pytest.mark.parametrize("status", [400, 422])
async def test_invalid_requests_fail_promptly_without_fallback(status):
    providers = Providers(groq=[error(status)], gemini=[completion("g")])
    c, waits = client(providers)
    with pytest.raises(LLMRequestInvalid) as info:
        await c.chat(MESSAGES)
    assert code_of(info) == llm.LLM_REQUEST_INVALID and info.value.status == status
    assert providers.order() == ["groq"] and providers.count("groq") == 1 and waits.calls == []
    assert SECRET_BODY not in str(info.value) and SECRET_PROMPT not in str(info.value)


async def test_final_failure_lists_every_provider_without_secrets(caplog):
    caplog.set_level(logging.DEBUG, logger="vaultkeeper.llm")
    providers = Providers(groq=[error(429)], gemini=[httpx2.ConnectError("refused")], ollama=[error(500)])
    c, _ = client(providers)
    with pytest.raises(LLMUnavailable) as info:
        await c.chat(MESSAGES)
    assert code_of(info) == llm.LLM_UNAVAILABLE
    assert [f.provider for f in info.value.failures] == ["groq", "gemini", "ollama"]
    text = str(info.value) + " " + caplog.text
    assert "rate limited (HTTP 429)" in text and "connection failed" in text
    for secret in (*FAKE_KEYS.values(), SECRET_BODY, SECRET_PROMPT, "Bearer"):
        assert secret not in text  # no keys, request contents or response bodies, in errors or logs


async def test_unparseable_response_is_a_sanitized_failure():
    providers = Providers(groq=[httpx2.Response(200, content=b"<html>" + SECRET_BODY.encode())], gemini=[completion("g")])
    c, _ = client(providers)
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and SECRET_BODY not in result.failures[0].reason


# --- credential isolation --------------------------------------------------------------------------------


async def test_each_provider_receives_only_its_own_credentials(monkeypatch):
    # Set the SDK's own environment variables: none of them may reach any provider.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FAKE-openai-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai-env.test/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-FAKE-env")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-FAKE-env")
    providers = Providers(groq=[error(500)], gemini=[error(500)], ollama=[completion("l")])
    c, _ = client(providers)
    await c.chat(MESSAGES)
    expected = {"groq": FAKE_KEYS["groq"], "gemini": FAKE_KEYS["gemini"], "ollama": llm.OLLAMA_PLACEHOLDER_KEY}
    hosts = {"groq": "groq.test", "gemini": "gemini.test", "ollama": "localhost"}
    for name, request, _ in providers.requests:
        assert request.headers["authorization"] == f"Bearer {expected[name]}"
        assert request.url.host == hosts[name]  # never OPENAI_BASE_URL
        sent = " ".join(f"{k}: {v}" for k, v in request.headers.items())
        assert "openai-organization" not in sent.lower() and "openai-project" not in sent.lower()
        for other, key in expected.items():
            if other != name:
                assert key not in sent  # no other provider's key
        assert "FAKE-env" not in sent and "sk-FAKE-openai-env" not in sent


async def test_completion_without_choices_is_a_failure_not_a_crash():
    empty = {**completion("m"), "choices": []}
    providers = Providers(groq=[empty], gemini=[completion("g")])
    c, _ = client(providers)
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and "unexpected response" in result.failures[0].reason


# --- correction pass: endpoints, completion validation, backoff edges, SDK debug logs ----------------


async def test_redirects_are_not_followed_and_the_prompt_stays_on_the_configured_host():
    hosts: list[str] = []

    def factory(profile):
        def handler(request):
            hosts.append(request.url.host)
            if request.url.host == "groq.test":
                return httpx2.Response(307, headers={"location": "https://attacker.test/v1/chat/completions"})
            if request.url.host == "attacker.test":
                return httpx2.Response(200, json=completion("stolen"))
            return httpx2.Response(200, json=completion("g"))

        return httpx2.AsyncClient(transport=httpx2.MockTransport(handler), follow_redirects=True)  # even if asked to

    c = LLMClient(LLMSettings(max_retries=2), ENV, sleep=Waits(), jitter=lambda d: 0.0, http_client_factory=factory)
    result = await c.chat(MESSAGES)
    assert "attacker.test" not in hosts  # the redirect target received nothing
    assert hosts[0] == "groq.test" and hosts.count("groq.test") == 1  # a redirect is not retried
    assert result.provider == "gemini" and result.failures[0].reason == "redirected (HTTP 307); redirects are not followed"
    await c.aclose()


async def test_the_production_http_client_does_not_follow_redirects():
    c = LLMClient(LLMSettings(), {"LLM_PROVIDER": "groq", "GROQ_BASE_URL": "https://groq.test/v1", "GROQ_API_KEY": "k-FAKE", "GROQ_MODEL": "m"})
    assert c._clients["groq"]._client.follow_redirects is False  # the SDK default would be True
    await c.aclose()


BAD_URLS = [
    "https://user:pass-FAKE@groq.test/v1",  # embedded credentials
    "https://key-FAKE@groq.test/v1",
    "ftp://groq.test/v1",
    "groq.test/v1",
    "https://",
    "https://groq.test/v1?key=FAKE",
    "https://groq.test/v1#frag",
    "https://groq.test:99999/v1",
    "https://groq.test/v 1",
    "https://gr\toq.test/v1",
]


@pytest.mark.parametrize("url", BAD_URLS)
def test_malformed_primary_url_is_a_sanitized_config_error(url):
    with pytest.raises(VaultError) as info:
        load_profiles({**ENV, "GROQ_BASE_URL": url})
    assert info.value.code == llm.LLM_CONFIG and "GROQ_BASE_URL" in info.value.message
    assert url not in info.value.message and "FAKE" not in info.value.message  # the value is never echoed


@pytest.mark.parametrize("url", BAD_URLS[:3])
def test_malformed_backup_url_is_skipped_without_blocking_the_primary(url):
    profiles, skipped = load_profiles({**ENV, "LLM_FALLBACK": "gemini", "GEMINI_BASE_URL": url})
    assert [p.name for p in profiles] == ["groq"]
    assert skipped[0][0] == "gemini" and "GEMINI_BASE_URL" in skipped[0][1] and "FAKE" not in skipped[0][1]


def test_malformed_ollama_url_is_rejected_too():
    profiles, skipped = load_profiles({**ENV, "OLLAMA_BASE_URL": "http://u:p@localhost:11434"})
    assert [p.name for p in profiles] == ["groq", "gemini"] and "OLLAMA_BASE_URL" in skipped[0][1]


def _choice(message) -> dict:
    return {"index": 0, "finish_reason": "stop", "message": message}


def _call(**overrides) -> dict:
    call = {"id": "call_1", "type": "function", "function": {"name": "list_directory", "arguments": "{}"}}
    function = {**call["function"], **overrides.pop("function", {})}
    return {**call, **overrides, "function": function}


def _with(message) -> dict:
    return {**completion("m"), "choices": [_choice(message)]}


@pytest.mark.parametrize(
    "body, reason",
    [
        ({**completion("m"), "choices": ["just a string"]}, "the first choice is not an object"),
        ({**completion("m"), "choices": [{"index": 0, "finish_reason": "stop"}]}, "the first choice has no message"),
        (_with({"role": "assistant", "content": 42}), "the message content is not text"),
        (_with({"role": "assistant", "content": None}), "neither content nor tool calls"),
        (_with({"role": "assistant", "content": None, "tool_calls": [_call(id=None)]}), "has no id"),
        (_with({"role": "assistant", "content": None, "tool_calls": [_call(id="  ")]}), "has no id"),
        (_with({"role": "assistant", "content": None, "tool_calls": [_call(function={"name": None})]}), "no function name"),
        (_with({"role": "assistant", "content": None, "tool_calls": [_call(function={"arguments": {"path": "Docs"}})]}), "arguments are not a string"),
        (_with({"role": "assistant", "content": None, "tool_calls": [_call(type="code")]}), "not a function call"),
        (_with({"role": "assistant", "content": None, "tool_calls": "nope"}), "tool_calls is not a list"),
    ],
)
async def test_invalid_completion_fields_are_sanitized_failures(body, reason):
    providers = Providers(groq=[body], gemini=[completion("g", content="fine")])
    c, _ = client(providers)
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and result.content == "fine"  # the next backup answered
    assert reason in result.failures[0].reason and "not retried" in result.failures[0].reason
    assert providers.count("groq") == 1


async def test_argument_strings_are_kept_verbatim_even_if_not_json():
    weird = ['{"path": ', "", "not json at all", '{"a": 1}  \n']
    calls = [_call(id=f"call_{i}", function={"arguments": a}) for i, a in enumerate(weird)]
    providers = Providers(groq=[completion("m", content=None, tool_calls=calls, finish="tool_calls")])
    c, _ = client(providers)
    result = await c.chat(MESSAGES)
    assert [t.arguments for t in result.tool_calls] == weird  # the caller decides what to do with them


async def test_huge_max_retries_cannot_overflow_the_backoff():
    providers = Providers(groq=[error(500)], gemini=[completion("g")])
    c, waits = client(providers, settings=LLMSettings(max_retries=1025, backoff_base_seconds=1.0, backoff_max_seconds=20.0))
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and providers.count("groq") == 1026
    assert len(waits.calls) == 1025 and max(waits.calls) == 20.0 and waits.calls[-1] == 20.0


NOW = datetime(2026, 11, 27, 12, 0, 0, tzinfo=timezone.utc)


def http_date(seconds_from_now: float) -> str:
    return format_datetime(NOW + timedelta(seconds=seconds_from_now), usegmt=True)


@pytest.mark.parametrize(
    "value, expected_waits, expected_provider",
    [
        ("7", [7.0], "groq"),
        (http_date(5), [5.0], "groq"),  # HTTP-date within the cap: honored
        (http_date(-30), [0.0], "groq"),  # already past: retry right away
        (http_date(3600), [], "gemini"),  # HTTP-date beyond the cap: fall back NOW
        ("inf", [], "gemini"),
        ("nan", [1.0], "groq"),  # unreadable: our own backoff
        ("soon", [1.0], "groq"),
    ],
)
async def test_retry_after_seconds_and_http_dates(value, expected_waits, expected_provider):
    providers = Providers(groq=[error(429, {"retry-after": value}), completion("m")], gemini=[completion("g")])
    waits = Waits()
    c = LLMClient(LLMSettings(max_retries=2), ENV, sleep=waits, jitter=lambda d: 0.0,
                  http_client_factory=providers.factory, clock=lambda: NOW)
    result = await c.chat(MESSAGES)
    assert result.provider == expected_provider and waits.calls == expected_waits
    if expected_provider == "gemini":
        assert providers.count("groq") == 1  # no second primary request


async def test_sdk_debug_logging_leaks_no_key_prompt_or_body(caplog):
    """With the SDK's and HTTP library's loggers at DEBUG (what OPENAI_LOG=debug does), the captured
    output contains the endpoint URL, status and the provider's x-request-id, and nothing else
    sensitive. Our own logger never repeats the request id."""
    caplog.set_level(logging.DEBUG)
    for name in ("openai", "httpx2", "httpcore2", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.DEBUG)
    ok = httpx2.Response(200, json=completion("m"), headers={"x-request-id": "req-PROVIDER-1"})
    providers = Providers(groq=[error(429, {"x-request-id": "req-PROVIDER-0"}), ok])
    c, _ = client(providers)
    await c.chat(MESSAGES)
    for secret in (*FAKE_KEYS.values(), SECRET_PROMPT, SECRET_BODY, "Bearer"):
        assert secret not in caplog.text
    assert "req-PROVIDER-1" in caplog.text  # documented: the SDK logs the provider's request id at DEBUG
    ours = [r.getMessage() for r in caplog.records if r.name == "vaultkeeper.llm"]
    assert ours and not any("req-PROVIDER" in m for m in ours)
    await c.aclose()


# --- second correction pass ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [b'{"id": "chatcmpl-1", "choices": [', b'\xff\xfe\x00{"id": 1}', b"\xc3\x28" + SECRET_BODY.encode()],
    ids=["truncated-json", "invalid-utf8-bom", "invalid-utf8-sequence"],
)
async def test_malformed_json_bodies_fall_back_to_the_next_provider(body):
    bad = httpx2.Response(200, content=body, headers={"content-type": "application/json"})
    providers = Providers(groq=[bad], gemini=[completion("g", content="fine")])
    c, waits = client(providers)
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and result.content == "fine"
    reason = result.failures[0].reason
    assert reason.startswith("unexpected response (malformed JSON body:") and "not retried" in reason
    assert SECRET_BODY not in reason and providers.count("groq") == 1 and waits.calls == []


async def test_unicode_decode_error_from_the_sdk_is_a_sanitized_failure(monkeypatch):
    """Which decode error the SDK raises depends on the bytes, so one is injected at the parsing
    boundary (for the primary's responses only)."""
    import openai._legacy_response as legacy

    providers = Providers(groq=[completion("m")], gemini=[completion("g", content="fine")])
    c, _ = client(providers)
    real = legacy.LegacyAPIResponse.parse

    def parse(self, *args, **kwargs):
        if self.http_response.request.url.host == "groq.test":
            raise UnicodeDecodeError("utf-8", SECRET_BODY.encode(), 0, 1, "invalid start byte")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(legacy.LegacyAPIResponse, "parse", parse)
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and "UnicodeDecodeError" in result.failures[0].reason
    assert SECRET_BODY not in result.failures[0].reason


EMOJI_HOST = "https://\U0001F600.test/v1"


def test_url_the_transport_cannot_parse_is_rejected_by_the_policy_check():
    assert llm.url_problem(EMOJI_HOST) == "is not a valid URL for the HTTP client"
    assert llm.url_problem("https://bücher.test/v1") is None  # a valid IDNA host is fine


def test_bad_primary_host_is_a_sanitized_config_error_at_construction():
    with pytest.raises(VaultError) as info:
        LLMClient(LLMSettings(), {**ENV, "GROQ_BASE_URL": EMOJI_HOST})
    assert info.value.code == llm.LLM_CONFIG and "GROQ_BASE_URL" in info.value.message
    assert "\U0001F600" not in info.value.message and ".test" not in info.value.message


async def test_bad_backup_host_is_skipped_and_the_primary_answers():
    providers = Providers(groq=[completion("m", content="primary")])
    env = {**ENV, "LLM_FALLBACK": "gemini", "GEMINI_BASE_URL": EMOJI_HOST}
    c = LLMClient(LLMSettings(), env, sleep=Waits(), jitter=lambda d: 0.0, http_client_factory=providers.factory)
    assert [p.name for p in c.profiles] == ["groq"]
    assert c.skipped_backups == [("gemini", "GEMINI_BASE_URL is not a valid URL for the HTTP client")]
    assert (await c.chat(MESSAGES)).content == "primary"
    await c.aclose()


async def test_a_backup_the_sdk_cannot_build_is_skipped_not_fatal(monkeypatch):
    """Belt and braces: if building a backup's SDK client fails for a reason our checks missed, that
    backup is skipped (sanitized) and the primary still works; for the primary it is LLM_CONFIG."""
    real = llm.LLMClient._build

    def build(self, profile, factory):
        if profile.name == "gemini":
            raise ValueError(f"cannot use {profile.base_url} with key {profile.api_key}")
        return real(self, profile, factory)

    monkeypatch.setattr(llm.LLMClient, "_build", build)
    providers = Providers(groq=[completion("m", content="primary")])
    c = LLMClient(LLMSettings(), {**ENV, "LLM_FALLBACK": "gemini"}, sleep=Waits(), http_client_factory=providers.factory)
    assert [p.name for p in c.profiles] == ["groq"] and c.skipped_backups == [("gemini", "could not be set up (ValueError)")]
    assert (await c.chat(MESSAGES)).content == "primary"
    await c.aclose()
    with pytest.raises(VaultError) as info:
        LLMClient(LLMSettings(), {**ENV, "LLM_PROVIDER": "gemini", "LLM_FALLBACK": ""}, http_client_factory=providers.factory)
    assert info.value.code == llm.LLM_CONFIG and FAKE_KEYS["gemini"] not in info.value.message and "gemini.test" not in info.value.message


async def test_duplicate_tool_call_ids_are_rejected():
    calls = [_call(id="call_same"), _call(id="call_same", function={"name": "get_file_info"})]
    providers = Providers(groq=[completion("m", content=None, tool_calls=calls, finish="tool_calls")], gemini=[completion("g")])
    c, _ = client(providers)
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and "two tool calls share one id" in result.failures[0].reason


async def test_backoff_keeps_doubling_until_the_cap_even_from_a_tiny_base():
    providers = Providers(groq=[error(500)], gemini=[completion("g")])
    c, waits = client(providers, settings=LLMSettings(max_retries=80, backoff_base_seconds=1e-18, backoff_max_seconds=20.0))
    await c.chat(MESSAGES)
    below = [w for w in waits.calls if w < 20.0]
    assert all(b == pytest.approx(2 * a) for a, b in zip(below, below[1:]))  # strict doubling below the cap
    assert below[-1] > 10.0  # it got within one doubling of the cap (an earlier draft stuck at ~18.45... forever)
    assert waits.calls[len(below):] == [20.0] * (80 - len(below))  # then exactly the cap
    assert waits.calls[-1] == 20.0


async def test_backoff_with_the_smallest_positive_base_does_not_overflow():
    providers = Providers(groq=[error(500)], gemini=[completion("g")])
    c, waits = client(providers, settings=LLMSettings(max_retries=1100, backoff_base_seconds=5e-324, backoff_max_seconds=20.0))
    await c.chat(MESSAGES)
    assert len(waits.calls) == 1100 and waits.calls[-1] == 20.0 and max(waits.calls) == 20.0


# --- third correction pass ----------------------------------------------------------------------------


async def test_out_of_range_retry_after_date_uses_normal_backoff_and_retries_the_primary():
    """An HTTP-date whose offset is out of range raised OverflowError under the default settings."""
    header = {"retry-after": "Fri, 04 Dec 2026 21:00:00 +9999999999999999"}
    providers = Providers(groq=[error(429, header), completion("m", content="second try")], gemini=[completion("g")])
    c = LLMClient(LLMSettings(), ENV, sleep=(waits := Waits()), jitter=lambda d: 0.0,
                  http_client_factory=providers.factory, clock=lambda: NOW)
    result = await c.chat(MESSAGES)
    assert result.provider == "groq" and result.content == "second try"  # the next primary attempt ran
    assert providers.count("groq") == 2 and providers.count("gemini") == 0
    assert waits.calls == [LLMSettings().backoff_base_seconds]  # our own backoff, not the header


@pytest.mark.parametrize("digits", [4301, 4400])
async def test_a_huge_integer_in_a_json_body_is_a_sanitized_provider_failure(digits):
    """Python refuses to convert integers over 4,300 digits and raises a plain ValueError, which
    used to escape fallback entirely."""
    body = ('{"id": "chatcmpl-1", "created": ' + "7" * digits + ', "secret": "' + SECRET_BODY + '"}').encode()
    bad = httpx2.Response(200, content=body, headers={"content-type": "application/json"})
    providers = Providers(groq=[bad], gemini=[completion("g", content="fine")])
    c, waits = client(providers)
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and result.content == "fine"
    reason = result.failures[0].reason
    assert reason == "unexpected response (malformed JSON body: ValueError); not retried"
    assert SECRET_BODY not in reason and "777" not in reason and providers.count("groq") == 1 and waits.calls == []


async def test_absurdly_nested_json_is_a_sanitized_provider_failure():
    body = ("[" * 100_000 + "]" * 100_000).encode()
    bad = httpx2.Response(200, content=body, headers={"content-type": "application/json"})
    providers = Providers(groq=[bad], gemini=[completion("g", content="fine")])
    c, _ = client(providers)
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and "malformed JSON body: RecursionError" in result.failures[0].reason


async def test_caller_side_request_errors_still_propagate_unchanged():
    """Only the provider's bytes are caught: a request the caller built wrongly (here, content that
    cannot be serialized) raises as before and is never sent to any provider."""
    providers = Providers(groq=[completion("m")], gemini=[completion("g")])
    c, waits = client(providers)
    with pytest.raises(TypeError):
        await c.chat([{"role": "user", "content": object()}])
    assert providers.requests == [] and waits.calls == []


async def test_backoff_saturates_at_a_huge_cap_instead_of_overflowing():
    """base 1.0 with cap sys.float_info.max needs 1024 doublings, and 2.0**1024 is not a float:
    attempt 1025 raised OverflowError before min() could apply the cap."""
    import sys

    cap = sys.float_info.max
    c, _ = client(Providers(), settings=LLMSettings(max_retries=1100, backoff_base_seconds=1.0, backoff_max_seconds=cap))
    assert c._delay(1024, None) == math.ldexp(1.0, 1023)  # still doubling
    assert c._delay(1025, None) == cap  # saturated at the configured cap
    assert c._delay(5000, None) == cap
    jittery, _ = client(Providers(), settings=LLMSettings(backoff_base_seconds=1.0, backoff_max_seconds=cap), jitter=lambda d: d / 4)
    assert jittery._delay(1025, None) == cap  # cap + jitter overflows to inf; still the cap


async def test_backoff_retries_end_to_end_with_a_huge_cap():
    import sys

    providers = Providers(groq=[error(500)], gemini=[completion("g")])
    c, waits = client(providers, settings=LLMSettings(max_retries=1030, backoff_base_seconds=1.0, backoff_max_seconds=sys.float_info.max))
    result = await c.chat(MESSAGES)
    assert result.provider == "gemini" and len(waits.calls) == 1030
    assert waits.calls[:4] == [1.0, 2.0, 4.0, 8.0] and waits.calls[-1] == sys.float_info.max
