"""Verificaciones en código sobre la respuesta de un modelo. El prompt no alcanza: se comprueba."""

from __future__ import annotations

import re

_CITE = re.compile(r"\[(\d+)\]")
_NUMBER = re.compile(r"\d+(?:[.,:/]\d+)*")


def cited_numbers(text: str) -> list[int]:
    return [int(n) for n in _CITE.findall(text)]


def citations_valid(text: str, n_context: int) -> bool:
    """Hay al menos una cita y todas apuntan a un fragmento realmente recuperado."""
    cites = cited_numbers(text)
    return bool(cites) and all(1 <= c <= n_context for c in cites)


def numbers_grounded(answer: str, context: str) -> bool:
    """Toda cifra de la respuesta (plazos, porcentajes, montos) debe figurar como número completo en los
    fragmentos citados: "10" no queda respaldado por "100 %" ni por "2010". Las referencias [n] no cuentan.
    Límite conocido: solo se comparan cifras escritas con dígitos, no "diez" ni "dos tercios"."""
    body = _CITE.sub("", answer)
    have = set(_NUMBER.findall(context))
    return all(n in have for n in _NUMBER.findall(body))
