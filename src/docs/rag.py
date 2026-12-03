"""Pipeline RAG: anonimizar la pregunta -> recuperar -> abstenerse si no hay sustento -> generar ->
verificar citas y cifras en código -> responder, o descartar la respuesta y dejar registro.

    pregunta ─► anonimizar ─► recuperar ─► ¿cobertura ≥ umbral? ─no─► ABSTENCIÓN (sin llamar al modelo)
                                                  │ sí
                                          generar (extractivo | LLM)
                                                  │
                          ¿modelo se abstuvo / citas inválidas / cifras sin respaldo? ─sí─► DESCARTADA
                                                  │ no
                          respuesta + citas + needs_human_review (temas clínicos) ─► registro JSONL
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.docs.anonymizer import Anonymizer, fold
from src.docs.generate import NO_SE, Generator, format_context
from src.docs.verify import cited_numbers, citations_valid, numbers_grounded
from src.docs.bm25 import Retrieved

# Temas que fuerzan revisión humana (vacío para el Club; el repo de protocolos médicos usa una lista clínica).
RISK_TERMS: tuple[str, ...] = ()  # en el piloto del Club no hay temas que fuercen revisión


class Retriever:  # protocolo mínimo: tanto BM25 como Chroma lo cumplen
    def search(self, query: str, k: int = 4) -> list[Retrieved]: ...


@dataclass
class RagConfig:
    k: int = 4
    min_coverage: float = 0.6  # ver README: preferimos abstenernos a responder fuera del corpus
    risk_terms: tuple[str, ...] = RISK_TERMS


@dataclass
class Answer:
    question_anonymized: str
    text: str | None
    citations: list[str] = field(default_factory=list)  # ids de fragmento: "doc#n"
    sources: list[str] = field(default_factory=list)  # lo mismo, legible: "estatuto, Art. 12, p. 5"
    abstained: bool = False
    reason: str | None = None
    needs_human_review: bool = False
    retrieved: list[Retrieved] = field(default_factory=list)
    latency_ms: float = 0.0
    masked: dict[str, int] = field(default_factory=dict)


class RagPipeline:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        anonymizer: Anonymizer,
        config: RagConfig | None = None,
        log_path: str | Path | None = None,
    ) -> None:
        self.retriever, self.generator, self.anonymizer = retriever, generator, anonymizer
        self.config = config or RagConfig()
        self.log_path = Path(log_path) if log_path else None

    def ask(self, question: str) -> Answer:
        t0 = time.perf_counter()
        # La pregunta puede traer nombres o cédulas: se anonimiza ANTES de buscar y de llamar a un modelo.
        anon = self.anonymizer.anonymize(question)
        q = anon.text
        hits = self.retriever.search(q, self.config.k)
        ans = Answer(question_anonymized=q, text=None, retrieved=hits, masked=anon.counts)
        ans.needs_human_review = any(t in fold(q) for t in self.config.risk_terms)

        if not hits or hits[0].coverage < self.config.min_coverage:
            self._abstain(ans, "sin_cobertura")
        else:
            raw = self.generator.generate(q, hits).strip()
            context = format_context(hits)
            if not raw or raw.upper().startswith(NO_SE):
                self._abstain(ans, "modelo_se_abstuvo")
            elif not citations_valid(raw, len(hits)):
                self._abstain(ans, "citas_invalidas")
            else:
                cited = sorted({n for n in cited_numbers(raw)})
                cited_ctx = "\n".join(hits[n - 1].chunk.text for n in cited)
                if not numbers_grounded(raw, cited_ctx):
                    self._abstain(ans, "cifras_no_respaldadas")
                else:
                    ans.text = raw
                    ans.citations = [hits[n - 1].chunk.id for n in cited]
                    ans.sources = [hits[n - 1].chunk.label for n in cited]
        ans.latency_ms = (time.perf_counter() - t0) * 1000
        self._log(ans)
        return ans

    @staticmethod
    def _abstain(ans: Answer, reason: str) -> None:
        ans.abstained, ans.reason = True, reason

    def _log(self, ans: Answer) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "ts": time.time(),
            "question": ans.question_anonymized,  # nunca la pregunta original
            "abstained": ans.abstained,
            "reason": ans.reason,
            "citations": ans.citations,
            "needs_human_review": ans.needs_human_review,
            "top_score": ans.retrieved[0].score if ans.retrieved else None,
            "latency_ms": round(ans.latency_ms, 1),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
