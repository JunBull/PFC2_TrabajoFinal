"""Pruebas unitarias para Sprint 3 y 4: event_extractor y xes_exporter (validación XSD)."""

from pathlib import Path

from src.event_extractor import extract_case_events
from src.schemas import ActivityType, CaseSegment
from src.xes_exporter import export_events_to_xes


def test_extractor_consolidates_contiguous_turns():
    seg = CaseSegment(case_id="H-010-C01", start_msg_idx=0, end_msg_idx=3, razon_corte="Inicio")
    msgs = [
        {"msg_idx": 0, "timestamp": "2026-03-09T10:12:00-05:00", "resource": "Cliente", "text": "quiero 200 bolsas kraft con mi logo"},
        {"msg_idx": 1, "timestamp": "2026-03-09T10:13:00-05:00", "resource": "Cliente", "text": "cuánto saldría en total?"},
        {"msg_idx": 2, "timestamp": "2026-03-09T10:41:00-05:00", "resource": "Operador", "text": "salen S/ 1.20 c/u, total S/ 240, entrega en 7 días hábiles"},
        {"msg_idx": 3, "timestamp": "2026-03-09T10:45:00-05:00", "resource": "Cliente", "text": "👍"},
    ]
    out = extract_case_events(seg, msgs, mock_llm=True)
    non_noise = [e for e in out.events if e.activity != ActivityType.RUIDO]
    assert len(non_noise) == 2
    assert non_noise[0].activity == ActivityType.SOLICITUD_COTIZACION
    assert non_noise[0].msg_idx == 1  # consolidado en el mensaje que completa la intención
    assert non_noise[1].activity == ActivityType.ENVIO_COTIZACION


def test_xes_export_and_xsd_validation(tmp_path: Path):
    seg1 = CaseSegment(case_id="H-010-C01", start_msg_idx=0, end_msg_idx=2, razon_corte="Inicio")
    seg2 = CaseSegment(case_id="H-010-C02", start_msg_idx=3, end_msg_idx=3, razon_corte="Solo ruido")
    msgs = [
        {"msg_idx": 0, "timestamp": "2026-03-09T10:12:00-05:00", "resource": "Cliente", "text": "quiero 200 bolsas, cuánto sale?"},
        {"msg_idx": 1, "timestamp": "2026-03-09T10:41:00-05:00", "resource": "Operador", "text": "salen S/ 1.20 c/u, total S/ 240"},
        {"msg_idx": 2, "timestamp": "2026-03-09T11:00:00-05:00", "resource": "Cliente", "text": "ya yapeé el adelanto [ARCHIVO_ADJUNTO]"},
        {"msg_idx": 3, "timestamp": "2026-03-10T09:00:00-05:00", "resource": "Cliente", "text": "👍"},
    ]
    events = extract_case_events(seg1, msgs, mock_llm=True).events + extract_case_events(seg2, msgs, mock_llm=True).events
    out_xes = tmp_path / "test_valid.xes"
    export_events_to_xes(events, out_xes)
    assert out_xes.exists()
    content = out_xes.read_text(encoding="utf-8")
    assert "H-010-C01" in content
    assert "H-010-C02" not in content  # caso vacío excluido por compuerta de integridad
    assert "Ruido_No_Transaccional" not in content
