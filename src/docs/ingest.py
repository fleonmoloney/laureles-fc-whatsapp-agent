"""Ingesta: documentos crudos -> anonimización -> fragmentos -> índice.

El texto original NO se guarda en el índice: solo se escribe el texto ya anonimizado. Si después de
anonimizar queda algún alias del padrón, la ingesta falla y no escribe nada.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.docs.anonymizer import Anonymizer
from src.docs.chunking import Chunk, chunk_document, save_index

SUFFIXES = {".md", ".txt"}


class AnonymizationLeak(RuntimeError):
    """Quedaron datos del padrón en el texto ya anonimizado."""


@dataclass(frozen=True)
class IngestReport:
    documents: int
    chunks: int
    masked: dict[str, int]


def ingest_dir(
    docs_dir: str | Path,
    anonymizer: Anonymizer,
    out_path: str | Path,
    max_words: int = 120,
) -> IngestReport:
    files = sorted(p for p in Path(docs_dir).iterdir() if p.suffix.lower() in SUFFIXES)
    if not files:
        raise FileNotFoundError(f"{docs_dir}: no hay documentos .md/.txt para ingerir")

    chunks: list[Chunk] = []
    masked: Counter[str] = Counter()
    for f in files:
        # El nombre del archivo también puede contener datos personales: se anonimiza igual.
        doc_id = anonymizer.anonymize(f.stem).text
        res = anonymizer.anonymize(f.read_text(encoding="utf-8"))
        masked.update(res.counts)
        chunks += chunk_document(doc_id, res.text, max_words)

    leaks = anonymizer.find_leaks("\n".join(f"{c.doc_id}\n{c.section}\n{c.text}" for c in chunks))
    if leaks:
        raise AnonymizationLeak(f"quedaron {len(leaks)} variante(s) del padrón sin enmascarar; no se escribió el índice")

    save_index(chunks, out_path)
    return IngestReport(len(files), len(chunks), dict(masked))
