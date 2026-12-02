"""Pruebas unitarias para Sprint 1: ingestion_parser y local_anonymizer."""

from src.ingestion_parser import parse_whatsapp_txt, partition_sublogs
from src.local_anonymizer import anonymize_text, anonymize_thread


def test_parse_whatsapp_multiline_and_media():
    raw = (
        "09/03/2026, 10:12 - Los mensajes y las llamadas están cifrados de extremo a extremo.\n"
        "09/03/2026, 10:12 - Rosa Huamán: Hola buenas, tienen bolsas kraft?\n"
        "qué medidas manejan?\n"
        "09/03/2026, 10:41 - Brandimp: Hola! Sí tenemos chica, mediana y grande.\n"
        "12/03/2026, 16:52 - Rosa Huamán: listo ya yapeé S/ 180 <Multimedia omitido>\n"
    )
    parsed = parse_whatsapp_txt(raw, thread_id="H-037")
    msgs = parsed["messages"]
    assert len(msgs) == 3
    assert msgs[0]["resource"] == "Cliente"
    assert "qué medidas manejan?" in msgs[0]["text"]
    assert msgs[1]["resource"] == "Operador"
    assert msgs[1]["timestamp"] == "2026-03-09T10:41:00-05:00"
    assert "[ARCHIVO_ADJUNTO]" in msgs[2]["text"]


def test_anonymizer_removes_pii_and_preserves_jargon():
    text1 = "Hola, soy Rosa Huamán, mi número es 987 654 321"
    out1 = anonymize_text(text1, salt="test_salt", mask_amounts=False)
    assert "Rosa" not in out1 and "Huamán" not in out1
    assert "[CLIENTE_HASH:" in out1
    assert "[TELEFONO]" in out1

    text2 = "Listo, ya te yapeé S/ 180, nro. de operación 04512873 <imagen omitida>"
    out2 = anonymize_text(text2, salt="test_salt", mask_amounts=True)
    assert "180" not in out2 and "04512873" not in out2
    assert "[MONTO_PAGADO]" in out2
    assert "[COD_OPERACION]" in out2

    text3 = "Envíalo a Av. Aviación 2450, dpto. 302, San Borja. Mi RUC es 10456789123, correo rosa.h@gmail.com"
    out3 = anonymize_text(text3, salt="test_salt", mask_amounts=False)
    assert "Aviación" not in out3 and "10456789123" not in out3 and "rosa.h@gmail.com" not in out3
    assert "[DIRECCION]" in out3 and "[DOC_ID]" in out3 and "[EMAIL]" in out3

    text4 = "Quiero 200 bolsas kraft troqueladas con mi logo, ya yapeo al toque"
    out4 = anonymize_text(text4, salt="test_salt", mask_amounts=False)
    assert "bolsas kraft troqueladas" in out4
    assert "yapeo" in out4


def test_anonymize_thread_strips_sender_raw_and_partitions():
    raw = (
        "09/03/2026, 10:12 - Carlos Mendoza: Hola, mi cel es 945112334\n"
        "09/03/2026, 10:15 - Brandimp: Gracias por escribir\n"
    )
    t = parse_whatsapp_txt(raw, thread_id="H-001")
    clean = anonymize_thread(t, salt="s1")
    for m in clean["messages"]:
        assert "sender_raw" not in m
        assert "Carlos" not in m["sender_alias"]
        assert "945112334" not in m["text"]

    subs = partition_sublogs([clean] * 20, threads_per_sublog=10)
    assert list(subs.keys()) == ["S01", "S02"]
    assert len(subs["S01"]) == 10
