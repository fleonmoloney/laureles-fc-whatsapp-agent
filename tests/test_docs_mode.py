"""Modo documentos: el RAG con citas verificadas detrás del webhook, con lista de números autorizados."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.access import Allowlist
from src.config import Settings
from src.main import DOCS_HANDOFF_ACK, DOCS_RATE_LIMIT_REPLY, DOCS_UNAUTHORIZED_REPLY, create_app
from tests.conftest import OPERATOR, ROOT, make_settings
from tests.test_webhook import post, text_event

SOCIO = "59891111111"
EXTRANO = "59899999999"


def docs_settings(**over):
    base = dict(knowledge_mode="docs", docs_dir=str(ROOT / "data" / "club"), faq_path="", handoff_ack=None)
    base.update(over)
    return make_settings(**base)


@pytest.fixture
def lista(tmp_path):
    p = tmp_path / "autorizados.json"
    p.write_text(json.dumps(["+598 91 111 111"]), encoding="utf-8")
    return str(p)


def client_for(settings, wa):
    return TestClient(create_app(settings, wa_client=wa))


def test_answers_from_the_bylaws_with_a_readable_source(wa):
    with client_for(docs_settings(), wa) as c:
        post(c, text_event("¿Qué pasa si debo tres cuotas?"))
    (to, body), = wa.sent
    assert to == SOCIO
    assert "pierde el derecho a votar" in body
    assert "Fuente: estatuto_ejemplo, Art. 7, p. 2" in body
    assert "no reemplaza" in body and "[1]" not in body


def test_a_question_without_support_goes_to_a_person_with_the_default_ack(wa):
    with client_for(docs_settings(), wa) as c:
        post(c, text_event("¿Quién es el presidente actual del Club?"))
        assert c.get("/health").json()["handoffs_recent"] == 1
    assert (SOCIO, DOCS_HANDOFF_ACK) in wa.sent
    assert any(to == OPERATOR and "presidente" in body for to, body in wa.sent)


def test_a_custom_ack_overrides_the_default(wa):
    with client_for(docs_settings(handoff_ack="Te responde Secretaría."), wa) as c:
        post(c, text_event("¿Quién es el presidente actual del Club?"))
    assert (SOCIO, "Te responde Secretaría.") in wa.sent


def test_unlisted_numbers_get_one_fixed_notice_and_no_answer(wa, lista):
    with client_for(docs_settings(allowlist_path=lista), wa) as c:
        post(c, text_event("¿Qué pasa si debo tres cuotas?", wa_id=EXTRANO, mid="m1"))
        post(c, text_event("¿Qué pasa si debo tres cuotas?", wa_id=EXTRANO, mid="m2"))
    assert wa.sent == [(EXTRANO, DOCS_UNAUTHORIZED_REPLY)]  # un aviso, nada del estatuto, nada al operador


def test_listed_numbers_and_the_operator_are_answered(wa, lista):
    with client_for(docs_settings(allowlist_path=lista), wa) as c:
        post(c, text_event("¿Qué pasa si debo tres cuotas?", wa_id=SOCIO, mid="m1"))
        post(c, text_event("¿Qué pasa si debo tres cuotas?", wa_id=OPERATOR, mid="m2"))
    assert [to for to, _ in wa.sent] == [SOCIO, OPERATOR]
    assert all("pierde el derecho a votar" in b for _, b in wa.sent)


def test_unauthorized_notice_can_be_disabled_by_the_deployment_never_by_default_in_faq_mode(wa, lista):
    # en modo FAQ no hay texto por defecto: sin UNAUTHORIZED_REPLY el número no autorizado no recibe nada
    s = make_settings(allowlist_path=lista)
    with client_for(s, wa) as c:
        post(c, text_event("¿Cuánto sale la cuota social?", wa_id=EXTRANO))
    assert wa.sent == []


def test_rate_limit_replies_once_per_minute_in_docs_mode(wa):
    with client_for(docs_settings(rate_limit_per_minute=1), wa) as c:
        for i in range(4):
            post(c, text_event("¿Qué pasa si debo tres cuotas?", mid=f"m{i}"))
    bodies = [b for _, b in wa.sent]
    assert len(bodies) == 2 and bodies[1] == DOCS_RATE_LIMIT_REPLY


def test_a_greeting_does_not_stop_the_agent_from_answering(wa):
    with client_for(docs_settings(), wa) as c:
        post(c, text_event("Hola, buenas tardes. Quería saber qué pasa si debo tres cuotas, gracias"))
    assert "pierde el derecho a votar" in wa.sent[0][1]


def test_a_cedula_in_the_message_never_reaches_the_logs(wa, caplog):
    with caplog.at_level("INFO"), client_for(docs_settings(), wa) as c:
        post(c, text_event("Soy 1.234.567-8, ¿qué pasa si debo tres cuotas?"))
    assert "1.234.567" not in caplog.text


def test_missing_roster_or_docs_dir_is_a_startup_error(wa, tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(docs_settings(roster_path=str(tmp_path / "no_existe.json")), wa_client=wa)
    with pytest.raises(FileNotFoundError):
        create_app(docs_settings(docs_dir=str(tmp_path / "vacia")), wa_client=wa)


def test_settings_from_env_in_docs_mode(tmp_path):
    base = {"WHATSAPP_VERIFY_TOKEN": "v", "WHATSAPP_APP_SECRET": "s", "WHATSAPP_ACCESS_TOKEN": "t",
            "WHATSAPP_PHONE_NUMBER_ID": "1", "WHATSAPP_API_VERSION": "vX", "KNOWLEDGE_MODE": "docs"}
    with pytest.raises(RuntimeError, match="DOCS_DIR"):
        Settings.from_env(base)
    s = Settings.from_env({**base, "DOCS_DIR": "data/club", "ALLOWLIST_PATH": "a.json"})  # FAQ_PATH no hace falta
    assert s.knowledge_mode == "docs" and s.docs_dir == "data/club" and s.allowlist_path == "a.json"
    with pytest.raises(RuntimeError, match="KNOWLEDGE_MODE"):
        Settings.from_env({**base, "KNOWLEDGE_MODE": "otro"})
    faq = {k: v for k, v in base.items() if k != "KNOWLEDGE_MODE"}
    with pytest.raises(RuntimeError, match="FAQ_PATH"):
        Settings.from_env(faq)


def test_allowlist_compares_digits_only_and_accepts_both_formats(tmp_path):
    a = Allowlist(["+598 91 111 111", "099-222-333"])
    assert a.allows("59891111111") and a.allows("+59891111111") and not a.allows("59891111112")
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"numbers": ["59893333333"]}), encoding="utf-8")
    assert Allowlist.load(p).allows("59893333333")
    p.write_text(json.dumps([123]), encoding="utf-8")
    with pytest.raises(ValueError):
        Allowlist.load(p)
