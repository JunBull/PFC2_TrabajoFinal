"""Sprint 4 (HU-08): Baseline heurístico tradicional (Grupo de Control X0)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta

from src.schemas import ActivityType, CaseSegment, EventRecord, ThreadSegmentationOutput

INACTIVITY_THRESHOLD = timedelta(hours=24)

# Reglas léxicas deterministas tradicionales (sin comprensión contextual LLM)
_LEXICAL_RULES: list[tuple[ActivityType, re.Pattern[str]]] = [
    (ActivityType.CONFIRMACION_ENTREGA, re.compile(r"(?i)\b(llegaron|entregado|recibido\s+conforme|recepci[oó]n)\b")),
    (ActivityType.COORDINACION_DESPACHO, re.compile(r"(?i)\b(motorizado|recojo|provincia|env[ií]o|despacho|shalom|olva)\b")),
    (ActivityType.CONFIRMACION_PAGO, re.compile(r"(?i)\b(confirmado|verificado|entra\s+a\s+producci[oó]n)\b")),
    (ActivityType.AVISO_PAGO, re.compile(r"(?i)\b(pago|pagu[eé]|adelanto|saldo|abono|transfer[ií]|dep[oó]sito|comprobante)\b")),
    (ActivityType.APROBACION_PEDIDO, re.compile(r"(?i)\b(aprobaron|aprobado|confirmamos|vamos\s+con|procedemos|acepto)\b")),
    (ActivityType.ENVIO_COTIZACION, re.compile(r"(?i)\b(c/u|total|cotizaci[oó]n|d[ií]as\s+h[aá]biles|plazo|sale\s+en)\b")),
    (ActivityType.SOLICITUD_COTIZACION, re.compile(r"(?i)\b(cotiza|cu[aá]nto|presupuesto|precio\s+de|quiero\s+\d+|necesito\s+\d+)\b")),
    (ActivityType.CONSULTA_CATALOGO, re.compile(r"(?i)\b(cat[aá]logo|medidas|materiales|modelos|tienen|hacen)\b")),
]


def segment_thread_heuristic(thread: dict) -> ThreadSegmentationOutput:
    """Segmenta casos cortando exclusivamente por ventana de inactividad > 24 horas."""
    msgs = thread.get("messages", [])
    thread_id = thread["thread_id"]
    if not msgs:
        return ThreadSegmentationOutput(thread_id=thread_id, segments=[])

    cuts = [0]
    prev_ts = datetime.fromisoformat(msgs[0]["timestamp"])
    for idx in range(1, len(msgs)):
        cur_ts = datetime.fromisoformat(msgs[idx]["timestamp"])
        if (cur_ts - prev_ts) > INACTIVITY_THRESHOLD:
            cuts.append(idx)
        prev_ts = cur_ts

    segments: list[CaseSegment] = []
    for k, start in enumerate(cuts):
        end = (cuts[k + 1] - 1) if (k + 1) < len(cuts) else (len(msgs) - 1)
        segments.append(
            CaseSegment(
                case_id=f"{thread_id}-C{k + 1:02d}",
                start_msg_idx=start,
                end_msg_idx=end,
                razon_corte="Inicio de hilo" if k == 0 else "Inactividad > 24 horas",
            )
        )
    return ThreadSegmentationOutput(thread_id=thread_id, segments=segments)


def classify_message_heuristic(text: str) -> ActivityType:
    """Clasifica un mensaje usando reglas léxicas simples sin desambiguación semántica."""
    for activity, pattern in _LEXICAL_RULES:
        if pattern.search(text):
            return activity
    return ActivityType.RUIDO


def run_heuristic_baseline_on_thread(thread: dict) -> tuple[ThreadSegmentationOutput, list[EventRecord]]:
    """Ejecuta segmentación de 24h y clasificación léxica sobre un hilo."""
    seg = segment_thread_heuristic(thread)
    msgs = thread.get("messages", [])
    events: list[EventRecord] = []

    for s in seg.segments:
        for m in msgs[s.start_msg_idx : s.end_msg_idx + 1]:
            events.append(
                EventRecord(
                    case_id=s.case_id,
                    msg_idx=m["msg_idx"],
                    activity=classify_message_heuristic(m["text"]),
                    timestamp=datetime.fromisoformat(m["timestamp"]),
                    resource=m["resource"],
                )
            )
    return seg, events
