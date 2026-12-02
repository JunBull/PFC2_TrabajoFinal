"""Pruebas unitarias para Sprint 2: schemas y case_segmenter."""

import pytest

from src.case_segmenter import segment_thread
from src.schemas import CaseSegment, ThreadSegmentationOutput, validar_continuidad


def test_validar_continuidad_ok_and_errors():
    ok = ThreadSegmentationOutput(
        thread_id="H-001",
        segments=[
            CaseSegment(case_id="H-001-C01", start_msg_idx=0, end_msg_idx=3, razon_corte="Inicio"),
            CaseSegment(case_id="H-001-C02", start_msg_idx=4, end_msg_idx=6, razon_corte="Recompra"),
        ],
    )
    validar_continuidad(ok, n_msgs=7)

    gap = ThreadSegmentationOutput(
        thread_id="H-001",
        segments=[
            CaseSegment(case_id="H-001-C01", start_msg_idx=0, end_msg_idx=2, razon_corte="Inicio"),
            CaseSegment(case_id="H-001-C02", start_msg_idx=4, end_msg_idx=6, razon_corte="Recompra"),
        ],
    )
    with pytest.raises(ValueError):
        validar_continuidad(gap, n_msgs=7)


def test_segment_thread_mock_retains_long_pause_and_splits_repurchase():
    thread = {
        "thread_id": "H-037",
        "messages": [
            {"msg_idx": 0, "timestamp": "2026-03-09T10:12:00-05:00", "resource": "Cliente", "text": "tienen bolsas kraft?"},
            {"msg_idx": 1, "timestamp": "2026-03-09T10:41:00-05:00", "resource": "Operador", "text": "salen S/ 1.20 c/u"},
            {"msg_idx": 2, "timestamp": "2026-03-12T16:40:00-05:00", "resource": "Cliente", "text": "ya me aprobaron el diseño"},
            {"msg_idx": 3, "timestamp": "2026-03-20T15:22:00-05:00", "resource": "Cliente", "text": "ya llegaron, quedaron bonitas"},
            {"msg_idx": 4, "timestamp": "2026-03-20T17:48:00-05:00", "resource": "Cliente", "text": "oye y cajas para delivery también hacen? necesito 100"},
            {"msg_idx": 5, "timestamp": "2026-03-20T18:10:00-05:00", "resource": "Operador", "text": "sí a S/ 2.50 c/u"},
        ],
    }
    seg = segment_thread(thread, mock_llm=True)
    validar_continuidad(seg, n_msgs=len(thread["messages"]))
    assert len(seg.segments) == 2
    assert (seg.segments[0].start_msg_idx, seg.segments[0].end_msg_idx) == (0, 3)
    assert (seg.segments[1].start_msg_idx, seg.segments[1].end_msg_idx) == (4, 5)
