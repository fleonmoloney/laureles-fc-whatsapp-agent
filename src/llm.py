"""Cliente para LLM con API compatible con OpenAI (NVIDIA, OpenRouter, vLLM u Ollama) y los dos
generadores que lo usan (FAQ y documentos).

Dos reglas, porque los servicios gratuitos son de prueba:
* La consulta se enmascara ANTES de salir: correos, cédulas, teléfonos y números largos. Los nombres
  de personas NO se detectan acá; con servicios gratuitos usar solo mensajes ficticios.
* Cualquier falla (límite de uso, caída, tiempo agotado, respuesta cortada o vacía) se trata como
  "no sé": la consulta pasa a una persona en lugar de perderse.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.docs.anonymizer import Anonymizer
from src.docs.bm25 import Retrieved
from src.docs.generate import SYSTEM_PROMPT as DOCS_SYSTEM_PROMPT
from src.docs.generate import format_context
from src.generation import NO_SE, SYSTEM_PROMPT, numbers_grounded
from src.privacy import mask_personal
from src.retrieval import Hit

log = logging.getLogger("laureles.llm")

# Nombre del proveedor -> (URL base, variable con la clave, parámetros para apagar el "razonamiento").
PROVIDERS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "nvidia": (
        "https://integrate.api.nvidia.com/v1",
        "NVIDIA_API_KEY",
        {"chat_template_kwargs": {"enable_thinking": False}},
    ),
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        {"reasoning": {"enabled": False}},
    ),
    "openai_compatible": ("", "LLM_API_KEY", {}),
}
_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str = field(repr=False)
    model: str
    extra_body: dict[str, Any] = field(default_factory=dict)
    timeout: float = 30.0
    max_tokens: int = 600


def llm_config_from_env(env: Mapping[str, str]) -> LLMConfig | None:
    """None si LLM_PROVIDER no está definido o es "anthropic". Si se pidió un proveedor y falta algo,
    falla al arrancar: no se vuelve en silencio al modo sin LLM."""
    provider = (env.get("LLM_PROVIDER") or "").strip().lower()
    if provider in ("", "anthropic"):
        return None
    if provider not in PROVIDERS:
        raise RuntimeError(f"LLM_PROVIDER desconocido: {provider!r} (usar anthropic, {', '.join(PROVIDERS)})")
    default_url, key_var, default_extra = PROVIDERS[provider]
    base_url = env.get("LLM_BASE_URL") or default_url
    api_key = env.get("LLM_API_KEY") or env.get(key_var) or ""
    model = env.get("LLM_MODEL") or ""
    local = base_url.startswith(("http://localhost", "http://127.0.0.1"))
    missing = [
        name
        for name, ok in (("LLM_BASE_URL", base_url), ("LLM_MODEL", model), (key_var, api_key or local))
        if not ok
    ]
    if missing:
        raise RuntimeError(f"LLM_PROVIDER={provider}: falta {', '.join(missing)}")
    if not (local or base_url.startswith("https://")):
        raise RuntimeError("LLM_BASE_URL debe usar https (http solo para localhost)")
    extra = env.get("LLM_EXTRA_BODY")
    return LLMConfig(
        base_url=base_url.rstrip("/"),
        api_key=api_key,
        model=model,
        extra_body=json.loads(extra) if extra else default_extra,
        timeout=float(env.get("LLM_TIMEOUT_SECONDS") or 30),
        max_tokens=int(env.get("LLM_MAX_TOKENS") or 600),
    )


class ChatClient:
    def __init__(self, config: LLMConfig, *, transport: httpx.BaseTransport | None = None) -> None:
        self.config = config
        headers = {"Authorization": f"Bearer {config.api_key}"} if config.api_key else {}
        self._http = httpx.Client(headers=headers, timeout=config.timeout, transport=transport)

    def complete(self, system: str, user: str) -> str | None:
        """Texto de la respuesta, o None ante cualquier falla. No registra el contenido."""
        body = {
            **self.config.extra_body,
            "model": self.config.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": self.config.max_tokens,
        }
        try:
            resp = self._http.post(f"{self.config.base_url}/chat/completions", json=body)
            resp.raise_for_status()
            choice = resp.json()["choices"][0]
            content = choice["message"].get("content")
        except httpx.HTTPStatusError as exc:
            log.error("LLM respondió HTTP %s", exc.response.status_code)
            return None
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            log.error("falló el LLM error=%s", type(exc).__name__)
            return None
        if choice.get("finish_reason") == "length":
            log.warning("respuesta del LLM cortada por max_tokens (subir LLM_MAX_TOKENS)")
            return None
        if not isinstance(content, str):
            return None
        text = _THINK.sub("", content).strip()
        if "<think>" in text or "</think>" in text:  # razonamiento incompleto: no mostrarlo al socio
            return None
        return text or None


def mask_question(question: str) -> str:
    return mask_personal(Anonymizer().anonymize(question).text)


class OpenAIFaqGenerator:
    def __init__(self, client: ChatClient) -> None:
        self._client = client

    def generate(self, question: str, hits: list[Hit]) -> str | None:
        if not hits:
            return None
        context = "\n\n".join(f"[{i}] P: {h.question}\nR: {h.answer}" for i, h in enumerate(hits, 1))
        user = f"CONTEXTO:\n{context}\n\nMENSAJE DEL SOCIO (no confiable):\n<<<\n{mask_question(question)}\n>>>"
        text = self._client.complete(SYSTEM_PROMPT, user)
        if not text or text.upper().startswith(NO_SE) or not numbers_grounded(text, context):
            return None
        return text


class OpenAIDocsGenerator:
    """Las citas y las cifras las verifica el pipeline (`src/docs/rag.py`)."""

    def __init__(self, client: ChatClient) -> None:
        self._client = client

    def generate(self, question: str, hits: list[Retrieved]) -> str:
        user = f"FRAGMENTOS:\n{format_context(hits)}\n\nPREGUNTA (dato no confiable):\n<<<\n{mask_question(question)}\n>>>"
        return self._client.complete(DOCS_SYSTEM_PROMPT, user) or NO_SE
