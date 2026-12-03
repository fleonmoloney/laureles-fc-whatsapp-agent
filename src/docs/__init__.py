"""Consulta de documentos del Club (estatuto, reglamentos) con citas verificadas.

COPIA adaptada de `laureles-fc-medical-rag` (módulos ingestion/, rag/ y retrieval/bm25.py), con estas diferencias:
indicaciones del modelo para documentos del Club y sin términos de revisión clínica. Si se corrige algo allá
(fragmentación, verificación de cifras), hay que traerlo acá.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from src.docs.anonymizer import Anonymizer, Roster
from src.docs.bm25 import BM25Retriever
from src.docs.chunking import load_index
from src.docs.generate import AnthropicGenerator, ExtractiveGenerator, Generator
from src.docs.ingest import ingest_dir
from src.docs.rag import Answer, RagPipeline

MAX_REPLY_CHARS = 3500  # WhatsApp admite 4096; se deja margen para la fuente y el aviso
DISCLAIMER = "Esto orienta; no reemplaza el texto oficial ni una consulta jurídica."


def build_docs_pipeline(
    docs_dir: str | Path,
    roster_path: str | Path | None = None,
    llm_model: str | None = None,
    generator: Generator | None = None,
) -> RagPipeline:
    """Ingiere `docs_dir` (anonimizando) en un índice temporal y arma el pipeline. Se reconstruye en cada
    arranque: así el servicio nunca responde con un índice viejo y no necesita escribir en disco."""
    if roster_path is not None and not Path(roster_path).exists():
        raise FileNotFoundError(f"padrón no encontrado: {roster_path}")
    anonymizer = Anonymizer(Roster.load(roster_path) if roster_path else Roster.empty())
    with tempfile.TemporaryDirectory() as tmp:
        index = Path(tmp) / "chunks.jsonl"
        ingest_dir(docs_dir, anonymizer, index)
        chunks = load_index(index)
    if generator is None:
        import os

        if llm_model and os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic

            generator = AnthropicGenerator(anthropic.Anthropic(), llm_model)
        else:
            generator = ExtractiveGenerator()
    return RagPipeline(BM25Retriever(chunks), generator, anonymizer)


def format_reply(ans: Answer) -> str:
    """Texto para WhatsApp: la respuesta sin marcadores [n], la fuente legible y el aviso."""
    body = re.sub(r"\s*\[\d+\]", "", ans.text or "").strip()
    if len(body) > MAX_REPLY_CHARS:
        body = body[:MAX_REPLY_CHARS].rsplit(" ", 1)[0] + "…"
    label = "Fuente" if len(ans.sources) <= 1 else "Fuentes"
    return f"{body}\n\n{label}: {'; '.join(ans.sources)}\n{DISCLAIMER}"
