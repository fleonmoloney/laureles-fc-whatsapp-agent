"""Recuperación léxica BM25 sin dependencias.

En documentos de protocolos pesan los términos exactos (plazos, grados, nombres de estudios), y BM25 es
reproducible y no descarga modelos. Su límite conocido es la brecha léxica: no entiende sinónimos.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from src.docs.anonymizer import fold
from src.docs.chunking import Chunk

_WORD = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
STOPWORDS = frozenset(
    "a al algo ante como con cual cuales cuando cuanto cuantos cuanta cuantas de del desde donde el ella "
    "ellos en entre es esta estan este esto fue ha hay la las le les lo los me mi mis muy no nos o para "
    "pero por que quien quienes se ser si sin sobre su sus te tiene tienen un una uno unos unas y ya "
    "tengo puedo puede pueden debo debe deben hacer hace hacen tener "
    # palabras de cortesía de un mensaje de chat: sin esto, "Hola, buenas tardes, quería saber..." baja la
    # cobertura y la pregunta se deriva. No se incluye "día(s)": en un estatuto importa ("10 días").
    "hola buenas buenos tardes noches gracias quiero queria quisiera saber consulta consultar favor disculpa perdon".split()
)


def stem(token: str) -> str:
    """Normalización mínima del plural en español, para reducir la brecha léxica más obvia."""
    if len(token) > 5 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def terms(text: str) -> list[str]:
    return [stem(t) for t in _WORD.findall(fold(text)) if t not in STOPWORDS]


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    score: float
    coverage: float  # fracción de los términos de la consulta presentes en el fragmento


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self._k1, self._b = k1, b
        self._tf = [Counter(terms(f"{c.section} {c.text}")) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = (sum(self._len) / len(chunks)) or 1.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 4) -> list[Retrieved]:
        q = terms(query)
        q_set = set(q)
        scored: list[Retrieved] = []
        for chunk, tf, length in zip(self.chunks, self._tf, self._len):
            score = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    score += self._idf[t] * f * (self._k1 + 1) / (f + self._k1 * (1 - self._b + self._b * length / self._avg))
            coverage = (sum(1 for t in q_set if t in tf) / len(q_set)) if q_set else 0.0
            scored.append(Retrieved(chunk, score, coverage))
        scored.sort(key=lambda r: (r.score, r.coverage), reverse=True)
        return [r for r in scored[:k] if r.score > 0]
