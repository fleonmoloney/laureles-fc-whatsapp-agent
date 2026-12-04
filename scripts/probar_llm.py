"""Pasa los mensajes etiquetados por el agente con el LLM configurado, sin WhatsApp.

    python -m scripts.probar_llm --limite 3                    # prueba rápida de la clave y el modelo
    python -m scripts.probar_llm --out results/eval_llm.md     # los 35 mensajes de ejemplo

Usar solo datos ficticios con servicios gratuitos. Hace como máximo una llamada por mensaje y espera
entre llamadas (--pausa) para respetar el límite por minuto.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from src.embeddings import build_embedder
from src.llm import ChatClient, OpenAIFaqGenerator, llm_config_from_env
from src.retrieval import FaqRetriever, faq_corpus, load_faq
from scripts.evaluate import load_rows


class CountingClient(ChatClient):
    calls = failures = 0

    def complete(self, system: str, user: str) -> str | None:
        self.calls += 1
        text = super().complete(system, user)
        self.failures += text is None
        return text


def main(argv: list[str] | None = None, client: CountingClient | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--faq", default="data/faq.example.json")
    ap.add_argument("--evalset", default="data/eval.example.jsonl")
    ap.add_argument("--umbral", type=float, default=None, help="por defecto, CONFIDENCE_THRESHOLD")
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--pausa", type=float, default=3.5, help="segundos entre llamadas")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    load_dotenv(args.env_file)
    if client is None:
        config = llm_config_from_env(os.environ)
        if config is None:
            sys.exit("Definir LLM_PROVIDER=nvidia, openrouter u openai_compatible")
        client = CountingClient(config)
    threshold = args.umbral if args.umbral is not None else float(os.environ.get("CONFIDENCE_THRESHOLD") or 0.8)

    entries = load_faq(args.faq)
    embedder = build_embedder(
        os.environ.get("EMBEDDER") or "tfidf",
        faq_corpus(entries),
        os.environ.get("EMBEDDER_MODEL") or "paraphrase-multilingual-MiniLM-L12-v2",
    )
    retriever = FaqRetriever(entries, embedder)
    generator = OpenAIFaqGenerator(client)
    rows = load_rows(Path(args.evalset))[: args.limite]

    counts = dict.fromkeys(("respondido (esperado en FAQ)", "respondido (debía derivarse)",
                            "derivado (debía responderse)", "derivado (correcto)"), 0)
    detail = []
    for row in rows:
        hits = retriever.search(row["message"], 3)
        reply, seconds = None, 0.0
        # Igual que el servicio con este umbral; se omite la llamada cuando igual se derivaría.
        if hits and hits[0].score >= threshold:
            start = time.perf_counter()
            reply = generator.generate(row["message"], hits)
            seconds = time.perf_counter() - start
            time.sleep(args.pausa)
        expected = row["expect"] is not None
        if reply:
            key = "respondido (esperado en FAQ)" if expected else "respondido (debía derivarse)"
        else:
            key = "derivado (debía responderse)" if expected else "derivado (correcto)"
        counts[key] += 1
        shown = (reply or "— derivado —").replace("\n", " ").replace("|", "/")
        detail.append(f"| {row['message']} | {row['expect'] or 'derivar'} | {shown} | {seconds:.1f} |")

    report = "\n".join([
        f"# Prueba con LLM: {client.config.model}",
        "",
        f"{len(rows)} mensajes, umbral {threshold}, {client.calls} llamadas, {client.failures} fallidas.",
        "Las respuestas marcadas como esperadas hay que **leerlas**: el script no juzga si son correctas.",
        "",
        *(f"- {k}: {v}" for k, v in counts.items()),
        "",
        "| Mensaje | Esperado | Respuesta | Segundos |",
        "|---|---|---|---|",
        *detail,
        "",
    ])
    print(report)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
    if client.calls and client.failures == client.calls:
        sys.exit("Todas las llamadas fallaron: revisar clave, modelo y URL (ver errores arriba).")


if __name__ == "__main__":
    main()
