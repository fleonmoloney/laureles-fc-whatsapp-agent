import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.llm import ChatClient, LLMConfig, OpenAIDocsGenerator, OpenAIFaqGenerator, llm_config_from_env, mask_question
from src.main import create_app
from src.retrieval import Hit
from src.whatsapp import describe_error
from tests.conftest import ACK, ROOT, make_settings
from tests.test_webhook import post, text_event

HIT = Hit("cuota", "cuotas", "¿Cuánto sale la cuota?", "La cuota es de $1.200 y vence el día 10.", 0.9)
CONFIG = LLMConfig("https://llm.example/v1", "clave-secreta", "modelo", {"reasoning": {"enabled": False}})


def client_with(content="ok", status=200, finish="stop", calls=None, error=None):
    def handler(request):
        if calls is not None:
            calls.append(request)
        if error:
            raise error
        return httpx.Response(status, json={"choices": [{"message": {"content": content}, "finish_reason": finish}]})

    return ChatClient(CONFIG, transport=httpx.MockTransport(handler))


def test_without_provider_there_is_no_openai_config():
    assert llm_config_from_env({}) is None
    assert llm_config_from_env({"LLM_PROVIDER": "anthropic"}) is None


@pytest.mark.parametrize("provider,key,host", [
    ("nvidia", "NVIDIA_API_KEY", "integrate.api.nvidia.com"),
    ("openrouter", "OPENROUTER_API_KEY", "openrouter.ai"),
])
def test_provider_presets(provider, key, host):
    cfg = llm_config_from_env({"LLM_PROVIDER": provider, "LLM_MODEL": "m", key: "k"})
    assert host in cfg.base_url and cfg.api_key == "k" and cfg.extra_body


@pytest.mark.parametrize("env", [
    {"LLM_PROVIDER": "nvidia", "LLM_MODEL": "m"},
    {"LLM_PROVIDER": "nvidia", "NVIDIA_API_KEY": "k"},
    {"LLM_PROVIDER": "otro"},
    {"LLM_PROVIDER": "openai_compatible", "LLM_MODEL": "m", "LLM_API_KEY": "k", "LLM_BASE_URL": "http://remoto/v1"},
])
def test_incomplete_or_unsafe_config_fails_at_startup(env):
    with pytest.raises(RuntimeError):
        llm_config_from_env(env)


def test_local_server_needs_no_key():
    cfg = llm_config_from_env(
        {"LLM_PROVIDER": "openai_compatible", "LLM_MODEL": "nemotron", "LLM_BASE_URL": "http://localhost:11434/v1"}
    )
    assert cfg.api_key == ""


def test_the_key_is_not_in_the_config_repr():
    assert "clave-secreta" not in repr(CONFIG)


def test_request_shape():
    calls = []
    assert client_with("hola", calls=calls).complete("sistema", "usuario") == "hola"
    request, = calls
    body = json.loads(request.content)
    assert str(request.url) == "https://llm.example/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer clave-secreta"
    assert body["model"] == "modelo" and body["temperature"] == 0 and body["reasoning"] == {"enabled": False}


@pytest.mark.parametrize("kwargs", [
    {"status": 429},
    {"status": 500},
    {"error": httpx.ReadTimeout("lento")},
    {"finish": "length"},
    {"content": None},
    {"content": "<think>sin cerrar"},
    {"content": "razonando</think> respuesta"},
])
def test_failures_become_none(kwargs):
    assert client_with(**kwargs).complete("s", "u") is None


def test_reasoning_block_is_removed():
    assert client_with("<think>mmm 55</think>La cuota vence el día 10.").complete("s", "u") == "La cuota vence el día 10."


def test_personal_data_is_masked_before_leaving():
    calls = []
    gen = OpenAIFaqGenerator(client_with("NO_SE", calls=calls))
    gen.generate("Soy 12345678, cel 099 123 456, mail a@b.com, ci 1.234.567-8", [HIT])
    sent = json.loads(calls[0].content)["messages"][1]["content"]
    for secret in ("12345678", "099 123 456", "a@b.com", "1.234.567-8"):
        assert secret not in sent
    assert mask_question("¿Vence el día 10 a las 15:30?") == "¿Vence el día 10 a las 15:30?"


def test_faq_generator_discards_invented_figures():
    assert OpenAIFaqGenerator(client_with("Sale $9.999.")).generate("cuota", [HIT]) is None
    assert OpenAIFaqGenerator(client_with("Sale $1.200.")).generate("cuota", [HIT]) == "Sale $1.200."


def test_docs_generator_abstains_on_failure():
    assert OpenAIDocsGenerator(client_with(status=429)).generate("q", []) == "NO_SE"


@pytest.mark.parametrize("mode", ["faq", "docs"])
def test_llm_outage_hands_the_query_to_a_person(wa, mode):
    broken = client_with(status=429)
    over = {"confidence_threshold": 0.0}
    if mode == "docs":
        over = {"knowledge_mode": "docs", "docs_dir": str(ROOT / "data" / "club"), "faq_path": ""}
        generator, question = OpenAIDocsGenerator(broken), "¿Qué pasa si debo tres cuotas?"
    else:
        generator, question = OpenAIFaqGenerator(broken), "¿Cuánto sale la cuota social?"
    with TestClient(create_app(make_settings(**over), wa_client=wa, generator=generator)) as c:
        post(c, text_event(question))
        assert c.get("/health").json()["handoffs_recent"] == 1
    assert ("59891111111", ACK) in wa.sent


def test_the_app_uses_the_provider_from_the_environment(monkeypatch, wa):
    seen = []
    monkeypatch.setattr(ChatClient, "complete", lambda self, s, u: seen.append(self.config.model) or "NO_SE")
    for k, v in {"LLM_PROVIDER": "nvidia", "LLM_MODEL": "nvidia/prueba", "NVIDIA_API_KEY": "k"}.items():
        monkeypatch.setenv(k, v)
    with TestClient(create_app(make_settings(confidence_threshold=0.0), wa_client=wa)) as c:
        post(c, text_event("¿Cuánto sale la cuota social?"))
    assert seen == ["nvidia/prueba"]


def test_error_description_has_codes_but_no_message():
    request = httpx.Request("POST", "https://graph.facebook.com/x")
    response = httpx.Response(400, request=request, json={"error": {"code": 131030, "message": "59891111111"}})
    text = describe_error(httpx.HTTPStatusError("x", request=request, response=response))
    assert text == "HTTP 400 codigo_meta=131030"
