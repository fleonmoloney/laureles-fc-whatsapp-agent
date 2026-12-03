"""Fragmentación por secciones, con metadatos para poder citar el origen exacto.

Una sección empieza en un encabezado Markdown (`## ...`) o, en texto plano, en una línea que abre un artículo
(`Artículo 12.- ...`, `Art. 12 - ...`, `ARTÍCULO 12: ...` o una línea que dice solo `Artículo 12`). Una mención
dentro de una oración ("conforme al Artículo 9 de este estatuto") no abre sección.

La página se toma de marcadores `[Página N]` o de saltos de página (`\f`, como los emite `pdftotext`). Sin
marcadores, el fragmento no lleva página. La página de un fragmento es la de la sección donde empieza.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

_HEADING = re.compile(r"^#{1,6}\s+(.*\S)\s*$")
_ART_HEAD = re.compile(r"(?i)^art(?:[íi]culo|\.)\s*(\d+)\s*[°º]?\s*(bis|ter|quater)?")
_ART_LINE = re.compile(
    r"(?i)^art(?:[íi]culo|\.)\s*(\d+)\s*[°º]?\s*(bis|ter|quater)?\s*(?:[.\-–—:)]+\s*(.*)|)$"
)
_PAGE = re.compile(r"(?i)^\[?\s*p[áa]gina\s+(\d+)\s*\]?$")


@dataclass(frozen=True)
class Chunk:
    id: str  # "<doc_id>#<n>": identifica el fragmento y es lo que se cita
    doc_id: str
    section: str
    text: str
    article: str | None = None  # "Art. 12", si el fragmento viene de un artículo
    page: int | None = None  # solo si el documento trae marcas de página

    @property
    def label(self) -> str:
        """Cómo se cita ante una persona: "estatuto, Art. 12, p. 5"."""
        where = self.article or (self.section if self.section != self.doc_id else None)
        parts = [self.doc_id] + ([where] if where else []) + ([f"p. {self.page}"] if self.page is not None else [])
        return ", ".join(parts)


def _article_label(number: str, suffix: str | None) -> str:
    return f"Art. {number}" + (f" {suffix.lower()}" if suffix else "")


def _iter_lines(text: str):
    """Genera (línea, página). Los marcadores de página no se devuelven como texto."""
    page = 1 if "\f" in text else None
    for raw in text.split("\n"):
        for i, piece in enumerate(raw.split("\f")):
            if i > 0:
                page = (page or 1) + 1
            m = _PAGE.match(piece.strip())
            if m:
                page = int(m.group(1))
                continue
            yield piece, page


def chunk_document(doc_id: str, text: str, max_words: int = 120) -> list[Chunk]:
    """Divide por secciones y empaqueta párrafos hasta `max_words`. Un párrafo más largo que el
    límite queda como un fragmento propio (no se corta una oración por la mitad). Un artículo nunca se
    mezcla con otro."""
    section, article, sec_page = doc_id, None, None
    paras: list[tuple[str, str | None, int | None, list[str]]] = []  # (sección, artículo, página, párrafos)
    buf: list[str] = []
    current: list[str] = []

    def end_paragraph() -> None:
        nonlocal current
        if current:
            buf.append(" ".join(current))
            current = []

    def flush() -> None:
        nonlocal buf
        body = [p for p in buf if p.strip()]
        if body:
            paras.append((section, article, sec_page, body))
        buf = []

    for line, pg in list(_iter_lines(text)) + [("", None)]:
        stripped = line.strip()
        head = _HEADING.match(line)
        art = None if head else _ART_LINE.match(stripped)
        if head or art:
            end_paragraph()
            flush()
            sec_page = pg
            if head:
                section = head.group(1)
                a = _ART_HEAD.match(section)
                article = _article_label(a.group(1), a.group(2)) if a else None
            else:
                article = _article_label(art.group(1), art.group(2))
                section = article.replace("Art.", "Artículo", 1)
                if art.group(3):
                    current.append(art.group(3).strip())
        elif stripped:
            if sec_page is None:
                sec_page = pg
            current.append(stripped)
        else:
            end_paragraph()
    flush()

    chunks: list[Chunk] = []
    for sec, art_label, page, body in paras:
        group: list[str] = []
        words = 0
        for p in body:
            n = len(p.split())
            if group and words + n > max_words:
                chunks.append(Chunk(f"{doc_id}#{len(chunks) + 1}", doc_id, sec, " ".join(group), art_label, page))
                group, words = [], 0
            group.append(p)
            words += n
        if group:
            chunks.append(Chunk(f"{doc_id}#{len(chunks) + 1}", doc_id, sec, " ".join(group), art_label, page))
    return chunks


def save_index(chunks: list[Chunk], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_index(path: str | Path) -> list[Chunk]:
    chunks = [
        Chunk(**json.loads(line))
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not chunks:
        raise ValueError(f"{path}: el índice está vacío")
    return chunks
