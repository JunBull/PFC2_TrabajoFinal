"""Sprint 1 (HU-02): Anonimización local irreversible por disociación (Ley N° 29733)."""

from __future__ import annotations

import hashlib
import os
import re
from copy import deepcopy
from typing import Any

# Lista blanca de términos técnicos del rubro gráfico/empaques y referencias geográficas genéricas
DOMAIN_WHITELIST = {
    "brandimp",
    "kraft",
    "couche",
    "couché",
    "microcorrugado",
    "corrugado",
    "duplex",
    "dúplex",
    "folcote",
    "troquelado",
    "troqueladas",
    "plastificado",
    "mate",
    "brillante",
    "bolsas",
    "bolsa",
    "cajas",
    "caja",
    "etiquetas",
    "stickers",
    "tarjetas",
    "brochures",
    "volantes",
    "yape",
    "plin",
    "yapeo",
    "yapeé",
    "plinear",
    "bcp",
    "interbank",
    "bbva",
    "scotiabank",
    "lima",
    "la victoria",
    "provincia",
    "delivery",
    "motorizado",
    "olva",
    "shalom",
    "cliente",
    "operador",
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_BANK_ACCOUNT_RE = re.compile(r"\b(?:\d{3}[-\s]?\d{7,8}[-\s]?\d[-\s]?\d{2}|\d{20}|\d{13,18})\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?51[\s-]?)?9\d{2}[\s-]?\d{3}[\s-]?\d{3}(?!\d)")
_RUC_RE = re.compile(r"\b(?:10|20)\d{9}\b")
_DNI_RE = re.compile(r"(?i)(?:dni(?:\s*(?:n[°º]?|:))?\s*)\d{8}\b|\b\d{8}\b(?=\s*(?:para|es\s+mi\s+dni|dni))")
_OP_CODE_RE = re.compile(
    r"(?i)(nro\.?\s*de\s*operaci[oó]n|n[°º]\s*(?:de\s*)?op(?:eraci[oó]n)?|c[oó]digo(?:\s*de\s*operaci[oó]n)?|op\.?)\s*[:#.-]?\s*(\d{5,12})"
)
_AMOUNT_RE = re.compile(r"(?i)(?:s\/\s*\.?\s*\d+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?\s*soles\b)")
_ADDRESS_RE = re.compile(
    r"(?i)\b(?:av\.?|avenida|jr\.?|jir[oó]n|calle|ca\.?|psje\.?|pasaje|mz\.?|urb\.?)"
    r"\s+[A-ZÁÉÍÓÚÑa-záéíóúñ0-9\s.,#-]{4,60}"
    r"(?:,\s*(?:dpto\.?|int\.?|tda\.?|piso|san\s+borja|miraflores|surco|la\s+victoria|lince|los\s+olivos|san\s+isidro|lima)[A-Za-zÁÉÍÓÚáéíóúÑñ0-9\s.,-]*)*"
)
_NAME_INTRO_RE = re.compile(
    r"(?i)\b(?:hola\s*,?\s*soy|me\s+llamo|mi\s+nombre\s+es|a\s+nombre\s+de)\s+"
    r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){0,2})"
)

_PLACEHOLDER_SPAN_RE = re.compile(r"\[[A-Z0-9_:]+\]")


def hash_identifier(value: str, salt: str | None = None) -> str:
    """Genera hash SHA-256 salado truncado a 6 caracteres hexadecimales (irreversible)."""
    used_salt = salt if salt is not None else os.getenv("ANON_SALT", "brandimp_default_local_salt")
    digest = hashlib.sha256(f"{used_salt}:{value.strip().lower()}".encode("utf-8")).hexdigest()
    return digest[:6]


def load_spacy_es():
    """Carga el modelo en español de spaCy (es_core_news_md) si está instalado."""
    try:
        import spacy
        return spacy.load("es_core_news_md")
    except Exception:
        return None


def _overlaps_protected(start: int, end: int, protected: list[tuple[int, int]]) -> bool:
    return any(not (end <= p_start or start >= p_end) for p_start, p_end in protected)


def anonymize_text(
    text: str,
    salt: str | None = None,
    nlp: Any = None,
    mask_amounts: bool = True,
) -> str:
    """Aplica cascada de disociación local: Regex + spaCy NER (con whitelist) + SHA-256."""
    out = text

    # 1. Reglas regex de PII deterministas
    out = _EMAIL_RE.sub("[EMAIL]", out)
    out = _PHONE_RE.sub("[TELEFONO]", out)
    out = _RUC_RE.sub("[DOC_ID]", out)
    out = _DNI_RE.sub(lambda m: re.sub(r"\d{8}", "[DOC_ID]", m.group(0)), out)
    out = _OP_CODE_RE.sub(lambda m: f"{m.group(1)} [COD_OPERACION]", out)
    out = _BANK_ACCOUNT_RE.sub("[CUENTA_BANCARIA]", out)
    out = _ADDRESS_RE.sub("[DIRECCION]", out)

    if mask_amounts:
        # En pagos/abonos se reemplaza por [MONTO_PAGADO] (Anexo A6.1)
        out = _AMOUNT_RE.sub("[MONTO_PAGADO]", out)

    # Nombres introducidos explícitamente ("soy Rosa Huamán")
    def _replace_intro_name(match: re.Match) -> str:
        full_name = match.group(1)
        if full_name.lower() in DOMAIN_WHITELIST:
            return match.group(0)
        prefix = match.group(0)[: match.start(1) - match.start(0)]
        return f"{prefix}[CLIENTE_HASH:{hash_identifier(full_name, salt=salt)}]"

    out = _NAME_INTRO_RE.sub(_replace_intro_name, out)

    # 2. Detección NER con spaCy protegida por lista blanca y placeholders existentes
    if nlp is not None:
        protected_spans = [(m.start(), m.end()) for m in _PLACEHOLDER_SPAN_RE.finditer(out)]
        doc = nlp(out)
        replacements: list[tuple[int, int, str]] = []
        for ent in doc.ents:
            if _overlaps_protected(ent.start_char, ent.end_char, protected_spans):
                continue
            ent_clean = ent.text.strip()
            if not ent_clean or ent_clean.lower() in DOMAIN_WHITELIST:
                continue
            if any(tok in DOMAIN_WHITELIST for tok in ent_clean.lower().split()):
                continue

            if ent.label_ == "PER":
                replacements.append(
                    (ent.start_char, ent.end_char, f"[CLIENTE_HASH:{hash_identifier(ent_clean, salt=salt)}]")
                )
            elif ent.label_ == "LOC" and len(ent_clean) > 4:
                replacements.append((ent.start_char, ent.end_char, "[DIRECCION]"))

        for start, end, repl in sorted(replacements, key=lambda x: x[0], reverse=True):
            out = out[:start] + repl + out[end:]

    return out


def anonymize_thread(
    thread: dict,
    salt: str | None = None,
    nlp: Any = None,
) -> dict:
    """Anonimiza un hilo completo y suprime sender_raw para evitar fuga de PII."""
    clean = deepcopy(thread)
    for msg in clean.get("messages", []):
        sender_raw = msg.pop("sender_raw", "")
        if msg.get("resource") == "Cliente" and sender_raw:
            msg["sender_alias"] = f"[CLIENTE_HASH:{hash_identifier(sender_raw, salt=salt)}]"
        else:
            msg["sender_alias"] = msg.get("resource", "Operador")

        # Enmascarar montos especialmente en avisos/confirmaciones o todo monto según A6.1
        text = msg.get("text", "")
        is_payment_ctx = bool(re.search(r"(?i)(yape|plin|transf|abono|adelanto|saldo|pagu[eé]|dep[oó]sito|captura)", text))
        msg["text"] = anonymize_text(text, salt=salt, nlp=nlp, mask_amounts=is_payment_ctx)

    return clean


def anonymize_sublogs(sublogs: dict[str, list[dict]], salt: str | None = None) -> dict[str, list[dict]]:
    """Ejecuta la anonimización sobre todos los sub-registros cargando spaCy una sola vez."""
    nlp = load_spacy_es()
    return {
        sub_id: [anonymize_thread(t, salt=salt, nlp=nlp) for t in threads]
        for sub_id, threads in sublogs.items()
    }
