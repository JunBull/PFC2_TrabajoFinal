"""Sprint 4 (HU-07): Serialización al estándar IEEE Std 1849-2016 (XES) y validación XSD."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pm4py
from lxml import etree

from src.schemas import ActivityType, EventRecord

DEFAULT_XSD_PATH = Path(__file__).resolve().parent.parent / "resources" / "xes-ieee-1849-2016.xsd"


def validate_xes_against_xsd(xes_path: Path, xsd_path: Path = DEFAULT_XSD_PATH) -> None:
    """Valida un archivo .xes contra el esquema XSD de IEEE Std 1849-2016 usando lxml."""
    xsd_doc = etree.parse(str(xsd_path))
    schema = etree.XMLSchema(xsd_doc)
    xml_doc = etree.parse(str(xes_path))

    # Normalizar namespace si pm4py escribió sin xmlns explícito en el elemento raíz
    root = xml_doc.getroot()
    if not root.tag.startswith("{"):
        ns = "http://www.xes-standard.org/"
        for elem in xml_doc.iter():
            if not elem.tag.startswith("{"):
                elem.tag = f"{{{ns}}}{elem.tag}"

    schema.assertValid(xml_doc)


def events_to_dataframe(events: list[EventRecord]) -> pd.DataFrame:
    """Filtra ruido, aplica compuerta de casos no vacíos y ordena cronológicamente."""
    valid_events = [ev for ev in events if ev.activity != ActivityType.RUIDO]
    if not valid_events:
        return pd.DataFrame(columns=["case:concept:name", "concept:name", "time:timestamp", "org:resource"])

    # Compuerta de integridad: conservar solo casos con >= 1 evento transaccional válido
    valid_cases = {ev.case_id for ev in valid_events}
    rows = [
        {
            "case:concept:name": ev.case_id,
            "concept:name": ev.activity.value,
            "time:timestamp": ev.timestamp,
            "org:resource": ev.resource,
            "_msg_idx": ev.msg_idx,
        }
        for ev in valid_events
        if ev.case_id in valid_cases
    ]
    df = pd.DataFrame(rows)
    df["time:timestamp"] = pd.to_datetime(df["time:timestamp"], utc=False)
    df = df.sort_values(by=["case:concept:name", "time:timestamp", "_msg_idx"]).drop(columns=["_msg_idx"])
    return df.reset_index(drop=True)


def export_events_to_xes(
    events: list[EventRecord],
    output_path: Path,
    xsd_path: Path = DEFAULT_XSD_PATH,
) -> Path:
    """Serializa eventos a .xes compatible con PM4Py y valida el archivo resultante con lxml."""
    df = events_to_dataframe(events)
    if df.empty:
        raise ValueError(f"No hay eventos transaccionales válidos para exportar en {output_path.name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    formatted_df = pm4py.format_dataframe(
        df,
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )
    # Eliminar columnas internas @@index / @@case_index que no son xs:Name en IEEE 1849
    clean_cols = [c for c in formatted_df.columns if not str(c).startswith("@@")]
    formatted_df = formatted_df[clean_cols]
    pm4py.write_xes(formatted_df, str(output_path))
    validate_xes_against_xsd(output_path, xsd_path=xsd_path)
    return output_path
