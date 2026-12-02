"""Sprint 3 (HU-05, HU-06): Extracción de atributos de evento con taxonomía cerrada."""

from __future__ import annotations

import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.schemas import ActivityType, CaseExtractionOutput, CaseSegment, EventRecord

load_dotenv()

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "PROMPT_EXTRACCION.txt"


def load_extraction_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    return prompt_path.read_text(encoding="utf-8")


def format_case_for_llm(case_id: str, messages: list[dict], start_idx: int, end_idx: int) -> str:
    lines = [f"Caso: {case_id}"]
    for m in messages[start_idx : end_idx + 1]:
        lines.append(f"[{m['msg_idx']}] {m['timestamp']} | {m['resource']} | {m['text']}")
    return "\n".join(lines)


def _call_gemini_extract(
    client: Any,
    contents: str,
    system_prompt: str,
    model_name: str = "gemini-2.5-flash",
    max_retries: int = 3,
) -> CaseExtractionOutput:
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config={
                    "system_instruction": system_prompt,
                    "temperature": 0.0,
                    "response_mime_type": "application/json",
                    "response_schema": CaseExtractionOutput,
                },
            )
            return CaseExtractionOutput.model_validate_json(resp.text)
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Error invocando Gemini en extracción: {last_err}")


def _classify_message_mock(text: str, resource: str) -> ActivityType:
    low = text.lower().strip()
    if re.fullmatch(r"[\s👍👌🙏😊❤️✨🔥]+|(?:gracias|muchas gracias|ok|oka|listo|dale|buenas(?:\s+(?:tardes|noches|d[ií]as))?|hola)[\s!.,]*", low):
        return ActivityType.RUIDO
    if resource == "Operador":
        if any(k in low for k in ("confirmado", "recibido", "conforme", "verificado", "entra a producci")) and any(
            k in low for k in ("adelanto", "saldo", "yape", "plin", "pago", "abono", "transfer")
        ):
            return ActivityType.CONFIRMACION_PAGO
        if any(k in low for k in ("c/u", "total", "entrega en", "días hábiles", "dias habiles", "sale s/", "salen [monto", "cotizaci", "precio")):
            return ActivityType.ENVIO_COTIZACION
        if any(k in low for k in ("motorizado", "recojo", "provincia", "shalom", "olva", "enviamos", "sale hoy", "envío a", "direcci", "[direccion]")):
            return ActivityType.COORDINACION_DESPACHO
        if any(k in low for k in ("entregado", "ya se entregó", "recepción")):
            return ActivityType.CONFIRMACION_ENTREGA
        if any(k in low for k in ("catálogo", "catalogo", "medidas", "modelos", "manejamos", "tenemos")):
            return ActivityType.CONSULTA_CATALOGO
        return ActivityType.RUIDO

    # Cliente
    if any(k in low for k in ("ya llegaron", "llegó el pedido", "llego el pedido", "quedaron", "recibí conforme", "recibi conforme", "todo conforme")):
        return ActivityType.CONFIRMACION_ENTREGA
    if (
        any(k in low for k in ("yapeé", "yapee", "yapeo", "plin", "plinear", "transferí", "transferi", "deposité", "deposite", "captura", "abono", "adelanto", "saldo"))
        and not any(k in low for k in ("cuánto", "cuanto", "cómo es el pago", "como se paga", "medios de pago"))
    ) or ("[archivo_adjunto]" in low and any(k in low for k in ("yape", "plin", "pago", "saldo", "adelanto", "pasé", "pase", "envío", "mando"))):
        return ActivityType.AVISO_PAGO
    if any(k in low for k in ("aprobaron", "aprobado", "vamos con", "procedemos", "confirmado el pedido", "confirmo el pedido", "dale con las", "hagamos las", "cerramos con")):
        return ActivityType.APROBACION_PEDIDO
    if any(k in low for k in ("recojo", "motorizado", "envíen", "envien", "shalom", "olva", "mi dirección", "[direccion]", "a qué hora llegan")):
        return ActivityType.COORDINACION_DESPACHO
    if any(k in low for k in ("cuánto sale", "cuanto sale", "cuánto saldría", "cuanto saldria", "cuánto cuesta", "cuanto cuesta", "cotiza", "presupuesto")) or (
        any(k in low for k in ("cuánto", "cuanto", "quiero", "necesito")) and re.search(r"\b\d+\b|ciento|millar|logo|color", low)
    ):
        return ActivityType.SOLICITUD_COTIZACION
    if any(k in low for k in ("catálogo", "catalogo", "medidas", "tienen", "hacen", "materiales", "modelos", "precios de")):
        return ActivityType.CONSULTA_CATALOGO
    return ActivityType.RUIDO


def _mock_extract_case(segment: CaseSegment, messages: list[dict]) -> CaseExtractionOutput:
    events: list[EventRecord] = []
    for m in messages[segment.start_msg_idx : segment.end_msg_idx + 1]:
        act = _classify_message_mock(m["text"], m["resource"])
        events.append(
            EventRecord(
                case_id=segment.case_id,
                msg_idx=m["msg_idx"],
                activity=act,
                timestamp=datetime.fromisoformat(m["timestamp"]),
                resource=m["resource"],
            )
        )
    return CaseExtractionOutput(case_id=segment.case_id, events=events)


def consolidate_and_ground_events(
    raw_output: CaseExtractionOutput,
    segment: CaseSegment,
    messages: list[dict],
) -> CaseExtractionOutput:
    """
    Asegura que timestamp y resource provengan exactamente del mensaje original
    y colapsa turnos atómicos contiguos del mismo actor con igual actividad (Hallazgo 1 Sprint 3).
    """
    msg_by_idx = {m["msg_idx"]: m for m in messages[segment.start_msg_idx : segment.end_msg_idx + 1]}
    grounded: list[EventRecord] = []

    for ev in sorted(raw_output.events, key=lambda e: e.msg_idx):
        orig = msg_by_idx.get(ev.msg_idx)
        if orig is None:
            continue
        grounded.append(
            EventRecord(
                case_id=segment.case_id,
                msg_idx=orig["msg_idx"],
                activity=ev.activity,
                timestamp=datetime.fromisoformat(orig["timestamp"]),
                resource=orig["resource"],
            )
        )

    # Consolidación de turnos contiguos del mismo emisor con la misma actividad no-ruido
    consolidated: list[EventRecord] = []
    for ev in grounded:
        if (
            consolidated
            and ev.activity != ActivityType.RUIDO
            and consolidated[-1].activity == ev.activity
            and consolidated[-1].resource == ev.resource
        ):
            # Verificar que no hubo mensaje de otro actor entre ambos índices
            intervening_other = any(
                msg_by_idx[idx]["resource"] != ev.resource
                for idx in range(consolidated[-1].msg_idx + 1, ev.msg_idx)
                if idx in msg_by_idx
            )
            if not intervening_other:
                consolidated[-1] = ev
                continue
        consolidated.append(ev)

    return CaseExtractionOutput(case_id=segment.case_id, events=consolidated)


def extract_case_events(
    segment: CaseSegment,
    messages: list[dict],
    client: Any = None,
    system_prompt: str | None = None,
    model_name: str = "gemini-2.5-flash",
    mock_llm: bool = False,
) -> CaseExtractionOutput:
    """Extrae la secuencia de eventos estructurados para un caso segmentado."""
    if mock_llm:
        raw_out = _mock_extract_case(segment, messages)
        return consolidate_and_ground_events(raw_out, segment, messages)

    if client is None:
        from google import genai
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY no configurada. Defínela en .env o usa --mock-llm para pruebas.")
        client = genai.Client()

    prompt = system_prompt or load_extraction_prompt()
    contents = format_case_for_llm(segment.case_id, messages, segment.start_msg_idx, segment.end_msg_idx)
    raw_out = _call_gemini_extract(client, contents, prompt, model_name=model_name)
    return consolidate_and_ground_events(raw_out, segment, messages)
