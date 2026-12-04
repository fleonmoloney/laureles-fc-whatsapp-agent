import json

import httpx
import pytest

from scripts import probar_llm, probar_whatsapp
from src.llm import LLMConfig
from tests.conftest import ROOT


@pytest.fixture
def wa_env(monkeypatch):
    for k, v in {"WHATSAPP_ACCESS_TOKEN": "t", "WHATSAPP_PHONE_NUMBER_ID": "123", "WHATSAPP_API_VERSION": "vTEST"}.items():
        monkeypatch.setenv(k, v)


def test_probar_whatsapp_sends_the_sample_template(wa_env, capsys):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"display_phone_number": "+1 555", "verified_name": "Test"})

    probar_whatsapp.main(["--env-file", "no-existe", "--a", "+598 99 123 456"], httpx.MockTransport(handler))
    sent = json.loads(calls[1].content)
    assert sent["to"] == "59899123456" and sent["template"]["name"] == "hello_world"
    assert "Credenciales OK" in capsys.readouterr().out


def test_probar_whatsapp_explains_an_expired_token(wa_env):
    transport = httpx.MockTransport(lambda r: httpx.Response(401, json={"error": {"code": 190, "message": "x"}}))
    with pytest.raises(SystemExit, match="venció"):
        probar_whatsapp.main(["--env-file", "no-existe"], transport)


def run_llm(content, status, args):
    def handler(request):
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})

    client = probar_llm.CountingClient(LLMConfig("https://x/v1", "k", "m"), transport=httpx.MockTransport(handler))
    probar_llm.main(
        ["--env-file", "no-existe", "--pausa", "0", "--faq", str(ROOT / "data" / "faq.example.json"),
         "--evalset", str(ROOT / "data" / "eval.example.jsonl"), *args],
        client,
    )


def test_probar_llm_reports(capsys):
    run_llm("NO_SE", 200, ["--umbral", "0", "--limite", "3"])
    out = capsys.readouterr().out
    assert "3 mensajes" in out and "3 llamadas, 0 fallidas" in out


def test_probar_llm_exits_with_error_when_every_call_fails():
    with pytest.raises(SystemExit, match="fallaron"):
        run_llm("", 401, ["--umbral", "0", "--limite", "2"])
