"""Sprint 1 (HU-01): Ingesta y parseo de exportaciones de WhatsApp (.txt UTF-8)."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

# Patrones comunes de exportación de WhatsApp en español (Android e iOS)
_WA_HEADER_RE = re.compile(
    r"^(?:\[)?(?P<date>\d{1,2}/\d{1,2}/\d{2,4}),?\s+"
    r"(?P<time>\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]\.?\s*m\.?)?)"
    r"(?:\])?\s*(?:-|\])\s*"
    r"(?P<body>.+)$",
    re.IGNORECASE,
)
_SENDER_SPLIT_RE = re.compile(r"^(?P<sender>[^:]{1,80}):\s(?P<text>.*)$")

_SYSTEM_PATTERNS = (
    "los mensajes y las llamadas están cifrados",
    "cambió tu código de seguridad",
    "creó el grupo",
    "añadió a",
    "salió del grupo",
    "este mensaje fue eliminado",
    "eliminaste este mensaje",
    "esperando este mensaje",
)

_MEDIA_MARKER_RE = re.compile(
    r"(?:<\s*(?:multimedia\s+omitido|imagen\s+omitida|audio\s+omitido|video\s+omitido|"
    r"sticker\s+omitido|documento\s+omitido|archivo\s+omitido|media\s+omitted)\s*>|"
    r"\(\s*archivo\s+adjunto\s*\)|"
    r"[\w\-]+\.(?:jpg|jpeg|png|pdf|webp)\s*\(archivo\s+adjunto\))",
    re.IGNORECASE,
)

DEFAULT_OPERATOR_ALIASES = {"brandimp", "brandimp ventas", "asesor brandimp", "operador"}


def _clean_invisible(line: str) -> str:
    return line.replace("\ufeff", "").replace("\u200e", "").replace("\u200f", "").replace("\u202f", " ").rstrip("\r\n")


def _parse_wa_datetime(date_str: str, time_str: str) -> str:
    """Normaliza fecha/hora de WhatsApp a ISO 8601 con zona horaria de Lima (-05:00)."""
    d_parts = date_str.split("/")
    day, month, year = int(d_parts[0]), int(d_parts[1]), int(d_parts[2])
    if year < 100:
        year += 2000

    t_norm = re.sub(r"\s+", " ", time_str.strip().lower()).replace(".", "")
    is_pm = "p m" in t_norm or "pm" in t_norm
    is_am = "a m" in t_norm or "am" in t_norm
    t_clean = re.sub(r"\s*[ap]\s*m\s*$", "", t_norm).strip()
    t_parts = [int(x) for x in t_clean.split(":")]
    hour = t_parts[0]
    minute = t_parts[1]
    second = t_parts[2] if len(t_parts) > 2 else 0

    if is_pm and hour < 12:
        hour += 12
    elif is_am and hour == 12:
        hour = 0

    dt = datetime(year, month, day, hour, minute, second)
    return f"{dt.isoformat()}-05:00"


def _normalize_media_markers(text: str) -> str:
    return _MEDIA_MARKER_RE.sub("[ARCHIVO_ADJUNTO]", text).strip()


def _is_system_notice(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in _SYSTEM_PATTERNS)


def parse_whatsapp_txt(
    raw_text: str,
    thread_id: str,
    operator_aliases: Iterable[str] | None = None,
) -> dict:
    """Convierte un historial exportado de WhatsApp en diccionario estructurado."""
    aliases = {a.strip().lower() for a in (operator_aliases or DEFAULT_OPERATOR_ALIASES)}
    messages: list[dict] = []

    for raw_line in raw_text.splitlines():
        line = _clean_invisible(raw_line)
        if not line.strip():
            continue

        match = _WA_HEADER_RE.match(line)
        if match:
            body = match.group("body")
            sender_match = _SENDER_SPLIT_RE.match(body)
            if not sender_match:
                # Aviso de sistema de WhatsApp sin emisor explícito
                continue

            sender = sender_match.group("sender").strip()
            text = _normalize_media_markers(sender_match.group("text"))
            if _is_system_notice(text):
                continue

            ts_iso = _parse_wa_datetime(match.group("date"), match.group("time"))
            resource = "Operador" if sender.lower() in aliases else "Cliente"
            messages.append(
                {
                    "msg_idx": len(messages),
                    "timestamp": ts_iso,
                    "resource": resource,
                    "sender_raw": sender,
                    "text": text,
                }
            )
        elif messages:
            # Mensaje multilínea: anexar al mensaje anterior preservando saltos
            extra = _normalize_media_markers(line)
            if extra:
                messages[-1]["text"] = f"{messages[-1]['text']}\n{extra}".strip()

    return {"thread_id": thread_id, "messages": messages}


def load_threads_from_dir(
    input_dir: Path,
    operator_aliases: Iterable[str] | None = None,
) -> list[dict]:
    """Carga y parsea todos los archivos .txt ordenados alfabéticamente desde input_dir."""
    files = sorted(input_dir.glob("*.txt"))
    threads: list[dict] = []
    for i, path in enumerate(files, start=1):
        thread_id = path.stem if re.match(r"^H-\d+$", path.stem) else f"H-{i:03d}"
        raw = path.read_text(encoding="utf-8")
        threads.append(parse_whatsapp_txt(raw, thread_id=thread_id, operator_aliases=operator_aliases))
    return threads


def partition_sublogs(threads: list[dict], threads_per_sublog: int = 10) -> dict[str, list[dict]]:
    """Particiona hilos en sub-registros disjuntos (S01..S25 de 10 hilos cada uno)."""
    sublogs: dict[str, list[dict]] = {}
    for idx in range(0, len(threads), threads_per_sublog):
        sub_num = (idx // threads_per_sublog) + 1
        sub_id = f"S{sub_num:02d}"
        sublogs[sub_id] = threads[idx : idx + threads_per_sublog]
    return sublogs


def save_sublogs_json(sublogs: dict[str, list[dict]], output_dir: Path) -> list[Path]:
    """Guarda cada sub-registro en JSON UTF-8."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for sub_id, threads in sublogs.items():
        out_path = output_dir / f"{sub_id}.json"
        out_path.write_text(
            json.dumps({"sublog_id": sub_id, "threads": threads}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        written.append(out_path)
    return written
