"""Sprint 2 (HU-03, HU-04): Segmentación semántica de hilos multicaso con Gemini 2.5 Flash."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.schemas import CaseSegment, ThreadSegmentationOutput, validar_continuidad

load_dotenv()

DEFAULT_PROMPT_PATH = Path(__file__).resolve().parent.parent / "prompts" / "PROMPT_SEGMENTACION.txt"
WINDOW_SIZE = 100
WINDOW_OVERLAP = 15


def load_segmentation_prompt(prompt_path: Path = DEFAULT_PROMPT_PATH) -> str:
    return prompt_path.read_text(encoding="utf-8")


def format_thread_for_llm(thread_id: str, messages: list[dict], index_offset: int = 0) -> str:
    lines = [f"Hilo: {thread_id}"]
    for i, m in enumerate(messages):
        idx = index_offset + i
        lines.append(f"[{idx}] {m['timestamp']} | {m['resource']} | {m['text']}")
    return "\n".join(lines)


def _call_gemini_segment(
    client: Any,
    contents: str,
    system_prompt: str,
    model_name: str = "gemini-2.5-flash",
    max_retries: int = 3,
) -> ThreadSegmentationOutput:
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
                    "response_schema": ThreadSegmentationOutput,
                },
            )
            return ThreadSegmentationOutput.model_validate_json(resp.text)
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Error invocando Gemini en segmentación: {last_err}")


def _mock_segment_thread(thread: dict) -> ThreadSegmentationOutput:
    """Modo simulado offline (solo para pruebas sin GEMINI_API_KEY)."""
    msgs = thread["messages"]
    thread_id = thread["thread_id"]
    if not msgs:
        return ThreadSegmentationOutput(thread_id=thread_id, segments=[])

    # Señales de inicio de nuevo caso luego de un cierre/entrega o nuevo producto explícito
    new_case_re = re.compile(
        r"(?i)\b(oye\s+y|hola.*quiero\s+(?:cotizar|hacer|pedir)\s+otro|otro\s+pedido|"
        r"nueva\s+cotizaci[oó]n|tambi[eé]n\s+hacen|para\s+otro\s+dise[ñn]o|hola\s+de\s+nuevo)\b"
    )
    cuts = [0]
    seen_delivery_or_payment = False
    for idx, m in enumerate(msgs):
        txt = m["text"].lower()
        if any(k in txt for k in ("ya llegaron", "recepción", "recibido conforme", "gracias por la entrega")):
            seen_delivery_or_payment = True
        if idx > 0 and m["resource"] == "Cliente":
            if new_case_re.search(m["text"]) or (
                seen_delivery_or_payment and any(w in txt for w in ("bolsas", "cajas", "stickers", "tarjetas", "cotiza", "tienen"))
            ):
                cuts.append(idx)
                seen_delivery_or_payment = False

    segments: list[CaseSegment] = []
    for k, start in enumerate(cuts):
        end = (cuts[k + 1] - 1) if (k + 1) < len(cuts) else (len(msgs) - 1)
        segments.append(
            CaseSegment(
                case_id=f"{thread_id}-C{k + 1:02d}",
                start_msg_idx=start,
                end_msg_idx=end,
                razon_corte="Inicio del hilo" if k == 0 else "Nueva intención de compra / recompra",
            )
        )
    out = ThreadSegmentationOutput(thread_id=thread_id, segments=segments)
    validar_continuidad(out, n_msgs=len(msgs))
    return out


def _renumber_and_validate(thread_id: str, raw_segments: list[CaseSegment], n_msgs: int) -> ThreadSegmentationOutput:
    """Normaliza continuidad de índices y enumera case_id como <thread_id>-C01, -C02, ..."""
    ordered = sorted(raw_segments, key=lambda s: s.start_msg_idx)
    fixed: list[CaseSegment] = []
    expected = 0
    for seg in ordered:
        start = expected
        end = max(start, min(seg.end_msg_idx, n_msgs - 1))
        if start >= n_msgs:
            break
        fixed.append(
            CaseSegment(
                case_id=f"{thread_id}-C{len(fixed) + 1:02d}",
                start_msg_idx=start,
                end_msg_idx=end,
                razon_corte=seg.razon_corte[:200],
            )
        )
        expected = end + 1
    if fixed and expected < n_msgs:
        last = fixed[-1]
        fixed[-1] = CaseSegment(
            case_id=last.case_id,
            start_msg_idx=last.start_msg_idx,
            end_msg_idx=n_msgs - 1,
            razon_corte=last.razon_corte,
        )
    out = ThreadSegmentationOutput(thread_id=thread_id, segments=fixed)
    validar_continuidad(out, n_msgs=n_msgs)
    return out


def segment_thread(
    thread: dict,
    client: Any = None,
    system_prompt: str | None = None,
    model_name: str = "gemini-2.5-flash",
    mock_llm: bool = False,
) -> ThreadSegmentationOutput:
    """Segmenta un hilo anonimizado en casos comerciales independientes."""
    msgs = thread.get("messages", [])
    thread_id = thread["thread_id"]
    if not msgs:
        return ThreadSegmentationOutput(thread_id=thread_id, segments=[])

    if mock_llm:
        return _mock_segment_thread(thread)

    if client is None:
        from google import genai
        if not os.getenv("GEMINI_API_KEY"):
            raise RuntimeError("GEMINI_API_KEY no configurada. Defínela en .env o usa --mock-llm para pruebas.")
        client = genai.Client()

    prompt = system_prompt or load_segmentation_prompt()

    # Hilos estándar (<= 120 mensajes): una sola invocación determinista
    if len(msgs) <= 120:
        contents = format_thread_for_llm(thread_id, msgs, index_offset=0)
        raw_out = _call_gemini_segment(client, contents, prompt, model_name=model_name)
        return _renumber_and_validate(thread_id, raw_out.segments, n_msgs=len(msgs))

    # Hilos extensos (> 120 mensajes): ventanas deslizantes con solapamiento contextual (Hallazgo 3)
    collected: list[CaseSegment] = []
    pos = 0
    while pos < len(msgs):
        win_start = max(0, pos - WINDOW_OVERLAP) if pos > 0 else 0
        win_end = min(len(msgs), pos + WINDOW_SIZE)
        slice_msgs = msgs[win_start:win_end]
        contents = format_thread_for_llm(thread_id, slice_msgs, index_offset=win_start)
        win_out = _call_gemini_segment(client, contents, prompt, model_name=model_name)

        for seg in sorted(win_out.segments, key=lambda s: s.start_msg_idx):
            if pos == 0:
                if seg.start_msg_idx < pos + WINDOW_SIZE:
                    collected.append(seg)
            else:
                # Ignorar segmentos completamente dentro del solapamiento previo
                if seg.end_msg_idx < pos:
                    continue
                if seg.start_msg_idx < pos and collected:
                    # El caso continúa desde la ventana anterior: extender fin del último segmento
                    prev = collected.pop()
                    collected.append(
                        CaseSegment(
                            case_id=prev.case_id,
                            start_msg_idx=prev.start_msg_idx,
                            end_msg_idx=max(prev.end_msg_idx, seg.end_msg_idx),
                            razon_corte=prev.razon_corte,
                        )
                    )
                else:
                    collected.append(seg)
        pos += WINDOW_SIZE

    return _renumber_and_validate(thread_id, collected, n_msgs=len(msgs))
