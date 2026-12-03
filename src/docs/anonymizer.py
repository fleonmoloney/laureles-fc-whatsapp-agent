"""Anonimización de texto en español ANTES de indexarlo o enviarlo a un modelo.

Enfoque: reglas + padrón de personas. No es un reconocedor de entidades (NER):

* Datos con formato (cédula, teléfono, correo, fecha de nacimiento) se detectan con expresiones regulares.
* Los NOMBRES se enmascaran únicamente si figuran en el padrón (`Roster`): lista de personas con sus
  variantes (nombre completo, apellido, apodo). Un nombre que no esté en el padrón NO se detecta.

Por eso la anonimización se verifica con `find_leaks` y la ingesta se aborta si queda algún alias del padrón.
Las fechas de episodios clínicos se conservan (son clínicamente relevantes); junto con otros datos podrían
permitir reidentificar a una persona, así que el resultado sigue siendo información sensible.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MIN_ALIAS_LEN = 3


def fold(text: str) -> str:
    """Minúsculas y sin tildes, conservando el largo del texto (para mapear posiciones al original)."""
    out = []
    for ch in text:
        base = unicodedata.normalize("NFD", ch)[0].lower()
        out.append(base if len(base) == 1 else ch)
    return "".join(out)


@dataclass(frozen=True)
class Roster:
    """Personas a proteger. Cada persona es un grupo de variantes de su nombre."""

    people: tuple[tuple[str, ...], ...]

    def __post_init__(self) -> None:
        for group in self.people:
            for alias in group:
                if len(alias.strip()) < MIN_ALIAS_LEN:
                    raise ValueError(f"alias demasiado corto para enmascarar sin falsos positivos: {alias!r}")

    @classmethod
    def from_groups(cls, groups: list[list[str]]) -> Roster:
        return cls(tuple(tuple(a.strip() for a in g) for g in groups))

    @classmethod
    def load(cls, path: str | Path) -> Roster:
        """Formato: {"people": [{"aliases": ["Nombre Apellido", "Apellido", "Apodo"]}, ...]}."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_groups([p["aliases"] for p in raw["people"]])

    @classmethod
    def empty(cls) -> Roster:
        return cls(())


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CI_LABELED = re.compile(
    r"(?i)\b(c\.?\s?i\.?|cédula(?:\s+de\s+identidad)?)(\s*(?:n[°ºo]\.?)?\s*:?\s*)(\d[\d.\-\s]{5,11}\d)"
)
_CI_FORMATTED = re.compile(r"(?<!\d)\d\.\d{3}\.\d{3}-\d(?!\d)")
_MOBILE = re.compile(r"(?<!\d)(?:\+?598[\s-]?)?09\d[\s-]?\d{3}[\s-]?\d{3}(?!\d)")
_PHONE_LABELED = re.compile(r"(?i)\b(tel(?:éfono)?\.?|cel(?:ular)?\.?|contacto)(\s*:?\s*)(\+?\d[\d\s-]{6,13}\d)")
_DOB = re.compile(
    r"(?i)\b(nacid[oa]\s+el|fecha\s+de\s+nacimiento|f\.\s?nac\.?)(\s*:?\s*)(\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4})"
)


@dataclass(frozen=True)
class AnonymizationResult:
    text: str
    counts: dict[str, int]


class Anonymizer:
    def __init__(self, roster: Roster | None = None) -> None:
        self.roster = roster or Roster.empty()
        pairs = sorted(
            {(fold(a), i) for i, group in enumerate(self.roster.people) for a in group},
            key=lambda p: -len(p[0]),  # primero las variantes más largas: "Martín Gómez" antes que "Martín"
        )
        self._alias_owner = {alias: i for alias, i in pairs}
        self._names = (
            re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(a) for a, _ in pairs) + r")(?![a-z0-9])")
            if pairs
            else None
        )

    def anonymize(self, text: str) -> AnonymizationResult:
        counts: Counter[str] = Counter()

        def labeled(token: str):
            def repl(m: re.Match) -> str:
                counts[token] += 1
                return f"{m.group(1)}{m.group(2)}[{token}]"

            return repl

        def plain(token: str):
            def repl(_: re.Match) -> str:
                counts[token] += 1
                return f"[{token}]"

            return repl

        text = _EMAIL.sub(plain("EMAIL"), text)
        text = _CI_LABELED.sub(labeled("CEDULA"), text)
        text = _CI_FORMATTED.sub(plain("CEDULA"), text)
        text = _MOBILE.sub(plain("TELEFONO"), text)
        text = _PHONE_LABELED.sub(labeled("TELEFONO"), text)
        text = _DOB.sub(labeled("FECHA_NACIMIENTO"), text)
        # Los nombres van al final: un correo como "martin.gomez@x.com" debe enmascararse entero como
        # correo, no quedar a medias con partes del nombre reemplazadas.
        text = self._mask_names(text, counts)
        return AnonymizationResult(text, dict(counts))

    def _mask_names(self, text: str, counts: Counter[str]) -> str:
        if self._names is None:
            return text
        folded = fold(text)
        numbering: dict[int, int] = {}  # persona -> n.º por orden de aparición en este texto
        out, last = [], 0
        for m in self._names.finditer(folded):
            person = self._alias_owner[m.group(0)]
            n = numbering.setdefault(person, len(numbering) + 1)
            out += [text[last : m.start()], f"[PERSONA_{n}]"]
            last = m.end()
            counts["PERSONA"] += 1
        out.append(text[last:])
        return "".join(out)

    def find_leaks(self, text: str) -> list[str]:
        """Variantes del padrón que siguen apareciendo en `text` (debería ser siempre una lista vacía)."""
        if self._names is None:
            return []
        return sorted({m.group(0) for m in self._names.finditer(fold(text))})
