"""Exercise provider selection and chat parameters at the SDK boundary."""

import json
from unittest.mock import AsyncMock, Mock

import pytest

from deeptutor.services.llm.config import LLMConfig, get_token_limit_kwargs
from deeptutor.services.llm.exceptions import LLMConfigError
from deeptutor.services.llm.openai_http_client import openai_sdk_client_kwargs
from deeptutor.services.llm.provider_core import openai_compat_provider
from deeptutor.services.llm.provider_factory import build_isolated_provider
from deeptutor.services.provider_registry import find_by_name, find_gateway
from deeptutor.services.settings.provider_probe import probe_provider


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("binding", "url", "model"),
    [
        (
            "bedrock",
            "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1",
            "openai.gpt-oss-20b-1:0",
        ),
        ("bedrock_mantle", "https://bedrock-mantle.us-east-1.api.aws/v1", "openai.gpt-oss-20b"),
    ],
)
async def test_bedrock_request(monkeypatch, binding, url, model):
    spec = find_by_name(binding)
    assert spec and spec.env_key == "AWS_BEARER_TOKEN_BEDROCK"
    assert find_gateway(api_base=url) is spec
    assert get_token_limit_kwargs(model, 128) == {"max_completion_tokens": 128}
    sdk = Mock()
    create = AsyncMock(return_value="pong")
    sdk.return_value.chat.completions.create = create
    sdk.return_value.aclose = AsyncMock()
    monkeypatch.setattr(openai_compat_provider, "AsyncOpenAI", sdk)
    provider = build_isolated_provider(
        LLMConfig(model=model, api_key="test-key", binding=binding, provider_name=binding)
    )
    try:
        result = await provider.chat([{"role": "user", "content": "ping"}], max_tokens=128)
    finally:
        await provider.aclose()
    assert result.content == "pong"
    assert sdk.call_args.kwargs["base_url"] == url
    assert sdk.call_args.kwargs["api_key"] == "test-key"
    create.assert_awaited_once()
    [call] = create.await_args_list
    body = call.kwargs
    assert body["model"] == model
    assert body["max_completion_tokens"] == 128
    assert "max_tokens" not in body


@pytest.mark.asyncio
async def test_runtime_skips_unsupported_model_listing():
    assert await probe_provider("bedrock", "", "unused") == {"status": "unavailable", "models": []}


def test_runtime_reasoning_is_not_visible_in_streamed_answers():
    from deeptutor.services.llm.bedrock_wire import Route, Stream

    decoder = Stream(
        Route("https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1", "openai.gpt-oss-20b-1:0")
    )
    chunks = [" <rea", "soning>fixture</rea", "soning>\nOK", " <reasoning>example"]
    events = ({"choices": [{"delta": {"content": chunk}}]} for chunk in chunks)
    output = [
        json.loads(part[6:])
        for event in events
        for part in decoder.feed(f"data: {json.dumps(event)}\n\n".encode())
    ]
    assert "".join(e["choices"][0]["delta"]["content"] for e in output) == "OK <reasoning>example"


def test_bedrock_model_family_keeps_completion_limit():
    for model in ("openai.gpt-6.2-astra", "global.openai.gpt-5.6-sol"):
        assert get_token_limit_kwargs(model, 128) == {"max_completion_tokens": 128}
    assert get_token_limit_kwargs("thirdparty.gpt-6", 128) == {"max_tokens": 128}


def test_iam_requires_operator_opt_in_and_an_aws_host(monkeypatch):
    from deeptutor_cli.setup_config import ModelSetup, SetupConfig, prepare_profiles

    config = SetupConfig(llm=ModelSetup(provider="bedrock", model="openai.gpt-oss-20b-1:0"))
    monkeypatch.delenv("DEEPTUTOR_BEDROCK_IAM", raising=False)
    with pytest.raises(ValueError, match="api_key_env"):
        prepare_profiles(config)
    with pytest.raises(LLMConfigError, match="DEEPTUTOR_BEDROCK_IAM"):
        openai_sdk_client_kwargs(api_key=None, base_url=None, spec=find_by_name("bedrock"))
    monkeypatch.setenv("DEEPTUTOR_BEDROCK_IAM", "1")
    assert not prepare_profiles(config)["llm"]["api_key"]
    for base in (
        "https://bedrock-runtime.us-west-2.amazonaws.com.example/openai/v1",
        "http://bedrock-runtime.us-west-2.amazonaws.com/openai/v1",
        "https://bedrock-mantle.us-west-2.api.aws/v1",
    ):
        with pytest.raises(LLMConfigError, match="regional AWS endpoint"):
            openai_sdk_client_kwargs(api_key=None, base_url=base, spec=find_by_name("bedrock"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("binding", "base", "service", "model"),
    [
        (
            "bedrock",
            "https://bedrock-runtime.us-west-2.amazonaws.com/openai/v1",
            "bedrock",
            "openai.gpt-oss-20b-1:0",
        ),
        (
            "bedrock_mantle",
            "https://bedrock-mantle.us-west-2.api.aws/v1",
            "bedrock-mantle",
            "openai.gpt-oss-20b",
        ),
    ],
)
async def test_signed_sdk_calls_for_services_agent_and_wizard(
    monkeypatch, binding, base, service, model
):
    httpx2 = pytest.importorskip("httpx2")
    pytest.importorskip("botocore")
    pytest.importorskip("openai", minversion="3.72")
    from deeptutor.runtime.agentic import client as agent
    from deeptutor_cli.init_wizard import probe_llm

    monkeypatch.setenv("DEEPTUTOR_BEDROCK_IAM", "1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "test-session")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "unrelated-env-token")
    captured = []

    def handle(_self, request):
        captured.append(request)
        content = "<reasoning>fixture</reasoning>\nOK" if binding == "bedrock" else "OK"
        return httpx2.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    async def async_handle(self, request):
        return handle(self, request)

    monkeypatch.setattr(httpx2.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", async_handle)
    ok, _, error = probe_llm(base_url=base, binding=binding, model=model, api_key="")
    assert ok, error
    provider = build_isolated_provider(
        LLMConfig(model=model, api_key="", base_url=base, binding=binding, provider_name=binding)
    )
    try:
        result = await provider.chat([{"role": "user", "content": "ping"}])
        assert result.content == "OK"
    finally:
        await provider.aclose()
    client = agent._build_openai_client(
        agent.LLMClientConfig(binding=binding, model=model, api_key="", base_url=base),
        disable_ssl_verify=False,
    )
    try:
        reply = await client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "hi"}]
        )
        assert reply.choices[0].message.content == "OK"
    finally:
        await client.close()
    assert len(captured) == 3
    for request in captured:
        assert str(request.url) == f"{base}/chat/completions"
        assert json.loads(request.content)["model"] == model
        auth = request.headers["authorization"]
        assert auth.startswith("AWS4-HMAC-SHA256 Credential=test-access/")
        assert f"/us-west-2/{service}/aws4_request" in auth
        assert request.headers["x-amz-security-token"] == "test-session"
