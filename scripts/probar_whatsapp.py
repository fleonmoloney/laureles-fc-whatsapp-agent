"""Comprueba las credenciales de WhatsApp Cloud API y envía un mensaje al número de prueba.

    python -m scripts.probar_whatsapp                        # solo verifica token e ID del número
    python -m scripts.probar_whatsapp --a 59899123456        # envía la plantilla de ejemplo hello_world
    python -m scripts.probar_whatsapp --a 59899123456 --texto "Hola"
    python -m scripts.probar_whatsapp --suscribir <WABA_ID>  # suscribe la app a la cuenta de WhatsApp

El texto libre solo se entrega si ese teléfono escribió en las últimas 24 h; la plantilla no lo requiere.
"""

from __future__ import annotations

import argparse
import os
import sys

import httpx
from dotenv import load_dotenv

from src.access import digits

HINTS = {
    190: "El token venció o es inválido. El temporal dura poco: generar otro en el panel.",
    100: "Revisar WHATSAPP_PHONE_NUMBER_ID (es un ID, no el teléfono) y la versión de la API.",
    131030: "El destinatario no está en la lista de números permitidos del número de prueba.",
    131047: "Pasaron más de 24 h desde el último mensaje del destinatario: usar plantilla.",
}


def check(resp: httpx.Response) -> dict:
    if resp.is_success:
        return resp.json()
    try:
        error = resp.json()["error"]
    except (ValueError, KeyError, TypeError):
        error = {}
    code = error.get("code")
    sys.exit(f"Meta respondió HTTP {resp.status_code} (código {code}): {error.get('message', '')}\n{HINTS.get(code, '')}")


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-file", default=".env")
    ap.add_argument("--a", help="destinatario en formato internacional, sin + (ej.: 59899123456)")
    ap.add_argument("--texto", help="texto libre en lugar de la plantilla hello_world")
    ap.add_argument("--suscribir", metavar="WABA_ID")
    args = ap.parse_args(argv)
    load_dotenv(args.env_file)
    needed = ("WHATSAPP_ACCESS_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "WHATSAPP_API_VERSION")
    missing = [k for k in needed if not os.environ.get(k)]
    if missing:
        sys.exit(f"Faltan variables: {', '.join(missing)}")
    token, phone_id, version = (os.environ[k] for k in needed)

    with httpx.Client(
        base_url=f"https://graph.facebook.com/{version}",
        headers={"Authorization": f"Bearer {token}"},
        timeout=15,
        transport=transport,
    ) as http:
        info = check(http.get(f"/{phone_id}", params={"fields": "display_phone_number,verified_name"}))
        print(f"Credenciales OK. Emisor: {info.get('display_phone_number')} ({info.get('verified_name')})")
        if args.suscribir:
            check(http.post(f"/{args.suscribir}/subscribed_apps"))
            print("App suscripta a la cuenta de WhatsApp.")
        if args.a:
            message = {"messaging_product": "whatsapp", "to": digits(args.a)}
            if args.texto:
                message.update(type="text", text={"body": args.texto})
            else:
                message.update(type="template", template={"name": "hello_world", "language": {"code": "en_US"}})
            check(http.post(f"/{phone_id}/messages", json=message))
            print("Meta aceptó el mensaje. Confirmar en el teléfono que llegó.")


if __name__ == "__main__":
    main()
