"""Lista de números autorizados a consultar al agente.

Formato del archivo: una lista JSON de números (`["59891111111", "+598 92 222 222"]`) o `{"numbers": [...]}`.
Se comparan solo los dígitos, así que `+598 91 111 111` y `59891111111` son el mismo número. El archivo
contiene datos personales: no se versiona (ver .gitignore).
"""

from __future__ import annotations

import json
import re
from pathlib import Path


def digits(wa_id: str) -> str:
    return re.sub(r"\D", "", wa_id)


class Allowlist:
    def __init__(self, numbers: list[str]) -> None:
        self._ids = {digits(n) for n in numbers if digits(n)}

    @classmethod
    def load(cls, path: str | Path) -> Allowlist:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        numbers = raw["numbers"] if isinstance(raw, dict) else raw
        if not isinstance(numbers, list) or not all(isinstance(n, str) for n in numbers):
            raise ValueError(f"{path}: se esperaba una lista de números como texto")
        return cls(numbers)

    def add(self, wa_id: str) -> None:
        if digits(wa_id):
            self._ids.add(digits(wa_id))

    def allows(self, wa_id: str) -> bool:
        return digits(wa_id) in self._ids

    def __len__(self) -> int:
        return len(self._ids)
