"""Generador de corpus conversacional sintético realista de Brandimp (250 hilos + Ground Truth).

Permite ejecutar, probar y validar el pipeline de punta a punta con chats en español
peruano coloquial (pausas > 24 h, recompras consecutivas, Yape/Plin, jerga gráfica y PII ficticio).
"""

from __future__ import annotations

import argparse
import csv
import random
from datetime import datetime, timedelta
from pathlib import Path

from src.schemas import ActivityType

FAKE_CLIENTS = [
    ("Rosa Huamán", "987 654 321", "rosa.h@gmail.com", "10456789123", "Av. Aviación 2450, dpto. 302, San Borja"),
    ("Carlos Mendoza", "945 112 334", "cmendoza@hotmail.com", "10723456112", "Jr. Gamarra 840, Tda. 12, La Victoria"),
    ("Lucía Quispe", "912 889 450", "lucia.q@yahoo.com", "10412983451", "Av. Arequipa 1520, Lince"),
    ("Miguel Torres", "998 321 765", "mtorres.ventas@gmail.com", "20512345678", "Calle Las Begonias 410, San Isidro"),
    ("Valeria Paredes", "976 543 210", "valeria.p@outlook.com", "10489123456", "Av. Benavides 3100, Surco"),
    ("Jorge Rojas", "954 778 901", "jrojas.peru@gmail.com", "10433221109", "Av. Universitaria 1890, Los Olivos"),
    ("Andrea Chávez", "961 234 890", "andrea.ch@gmail.com", "10478912345", "Av. Pardo 620, Miraflores"),
    ("Diego Salazar", "933 445 667", "dsalazar@empresa.pe", "20601234567", "Av. Argentina 2140, Cercado de Lima"),
]

PRODUCTS = [
    ("bolsas kraft con asa", "mediana", 300, "S/ 1.20", "S/ 360"),
    ("cajas microcorrugadas para delivery", "20x20", 100, "S/ 2.50", "S/ 250"),
    ("etiquetas adhesivas troqueladas", "5x5 cm", 500, "S/ 0.30", "S/ 150"),
    ("tarjetas personales en couché mate", "9x5 cm", 1000, "S/ 0.12", "S/ 120"),
    ("cajas dúplex personalizadas", "15x15x8", 200, "S/ 1.85", "S/ 370"),
    ("bolsas boutique plastificadas", "grande", 250, "S/ 2.10", "S/ 525"),
]


def _fmt_wa(dt: datetime) -> str:
    return dt.strftime("%d/%m/%Y, %H:%M")


def _generate_case_messages(
    rng: random.Random,
    start_dt: datetime,
    client_name: str,
    phone: str,
    email: str,
    ruc: str,
    address: str,
    case_id: str,
    include_pii: bool,
) -> tuple[list[tuple[datetime, str, str, ActivityType]], datetime]:
    """Construye la secuencia realista de mensajes para una transacción comercial."""
    prod, size, qty, unit_p, total_p = rng.choice(PRODUCTS)
    msgs: list[tuple[datetime, str, str, ActivityType]] = []
    cur = start_dt

    # 50% inicia consultando catálogo (incluye ocasionalmente pregunta sobre medios de pago)
    if rng.random() < 0.65:
        intro = f"Hola buenas, soy {client_name}, " if include_pii else "Hola buenas, "
        q_extra = " qué medidas manejan y cómo es el pago?" if rng.random() < 0.25 else " qué medidas manejan?"
        msgs.append((cur, client_name, f"{intro}tienen {prod}?{q_extra}", ActivityType.CONSULTA_CATALOGO))
        cur += timedelta(minutes=rng.randint(3, 18))
        if rng.random() < 0.45:
            msgs.append((cur, "Brandimp", f"Hola! Sí tenemos {prod} en chica, {size} y grande.", ActivityType.CONSULTA_CATALOGO))
            cur += timedelta(minutes=rng.randint(2, 10))

    # Solicitud de cotización (a veces fragmentada en 2 mensajes seguidos o con jerga)
    qty_txt = f"{qty}" if rng.random() < 0.8 else f"{qty // 100} cientos"
    if rng.random() < 0.35:
        msgs.append((cur, client_name, f"quiero {qty_txt} {size} con mi logo a 1 color", ActivityType.SOLICITUD_COTIZACION))
        cur += timedelta(minutes=1)
        msgs.append((cur, client_name, "cuánto saldría en total?", ActivityType.SOLICITUD_COTIZACION))
    else:
        msgs.append((cur, client_name, f"quiero {qty_txt} {size} con mi logo a 1 color, cuánto saldría?", ActivityType.SOLICITUD_COTIZACION))

    # Abandono temprano (~12% de casos)
    if rng.random() < 0.10:
        return msgs, cur

    cur += timedelta(minutes=rng.randint(8, 45))
    plazo = rng.choice([5, 7, 10])
    msgs.append(
        (cur, "Brandimp", f"Salen {unit_p} c/u, total {total_p}, entrega en {plazo} días hábiles.", ActivityType.ENVIO_COTIZACION)
    )

    # Abandono tras cotización (~15% de casos)
    if rng.random() < 0.15:
        cur += timedelta(minutes=rng.randint(2, 20))
        msgs.append((cur, client_name, "ok gracias, lo reviso y te aviso", ActivityType.RUIDO))
        return msgs, cur

    # Pausa realista de 28h a 80h mientras el cliente aprueba diseño (desafía corte fijo 24h)
    if rng.random() < 0.55:
        cur += timedelta(hours=rng.randint(28, 80))
        aprob_txt = rng.choice([
            f"Disculpa la demora, ya me aprobaron el diseño, vamos con las {qty}",
            f"Hola! ya quedó el arte aprobado, dale con las {qty}",
            f"Confirmado el pedido de las {qty}, procedemos con el diseño",
        ])
    else:
        cur += timedelta(hours=rng.randint(1, 10))
        aprob_txt = f"Listo, aprobado el diseño, vamos con las {qty}"

    if include_pii and rng.random() < 0.4:
        aprob_txt += f". Mi RUC es {ruc} para la factura, correo {email}"

    msgs.append((cur, client_name, aprob_txt, ActivityType.APROBACION_PEDIDO))

    # Aviso de pago adelanto (Yape/Plin + marcador multimedia)
    cur += timedelta(minutes=rng.randint(10, 60))
    op_code = f"{rng.randint(10000000, 99999999)}"
    pay_amt = f"S/ {rng.choice([90, 120, 150, 180, 200])}"
    pay_variant = rng.choice([
        f"listo ya yapeé el 50 % ({pay_amt}), nro. de operación {op_code} <Multimedia omitido>",
        f"ahí te pasé el plin de {pay_amt} <imagen omitida>",
        f"ya transferí el adelanto de {pay_amt} op {op_code} <Multimedia omitido>",
    ])
    msgs.append((cur, client_name, pay_variant, ActivityType.AVISO_PAGO))

    cur += timedelta(minutes=rng.randint(4, 25))
    msgs.append((cur, "Brandimp", "Recibido, adelanto confirmado, entra a producción", ActivityType.CONFIRMACION_PAGO))

    # Segundo pago (saldo tras producción, días después) en ~60% de ventas
    if rng.random() < 0.65:
        cur += timedelta(days=rng.randint(3, 8), hours=rng.randint(1, 5))
        op_code2 = f"{rng.randint(10000000, 99999999)}"
        msgs.append(
            (cur, client_name, f"Hola, me avisaron que ya está listo. Ahí te pasé el saldo por plin op {op_code2} <Multimedia omitido>", ActivityType.AVISO_PAGO)
        )
        cur += timedelta(minutes=rng.randint(5, 20))
        msgs.append((cur, "Brandimp", "Conforme, saldo recibido", ActivityType.CONFIRMACION_PAGO))

    # Coordinación de despacho
    cur += timedelta(minutes=rng.randint(5, 30))
    if rng.random() < 0.6:
        msgs.append((cur, "Brandimp", f"Sale hoy con motorizado a {address}", ActivityType.COORDINACION_DESPACHO))
    else:
        msgs.append((cur, "Brandimp", "Ya está listo para recojo en nuestra tienda de La Victoria o envío por Shalom", ActivityType.COORDINACION_DESPACHO))
        cur += timedelta(minutes=rng.randint(5, 25))
        msgs.append((cur, client_name, f"Porfa envíen por motorizado a {address}, mi cel es {phone}", ActivityType.COORDINACION_DESPACHO))

    # Confirmación de entrega + ruido opcional
    cur += timedelta(hours=rng.randint(3, 8))
    msgs.append((cur, client_name, rng.choice(["Ya llegaron, quedaron bonitas, gracias!", "Pedido recibido conforme, todo excelente!"]), ActivityType.CONFIRMACION_ENTREGA))

    if rng.random() < 0.45:
        cur += timedelta(minutes=rng.randint(1, 5))
        msgs.append((cur, client_name, rng.choice(["👍", "Muchas gracias!", "Excelente servicio 🙏"]), ActivityType.RUIDO))

    return msgs, cur


def generate_synthetic_corpus(
    raw_dir: Path,
    gt_csv: Path,
    n_threads: int = 250,
    seed: int = 2026,
) -> tuple[int, int, int]:
    """Genera 250 exportaciones WhatsApp (.txt) y su Ground Truth tabular."""
    rng = random.Random(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    gt_csv.parent.mkdir(parents=True, exist_ok=True)

    gt_rows: list[list] = []
    total_msgs = 0
    total_cases = 0

    base_start = datetime(2026, 1, 5, 9, 0)

    for i in range(1, n_threads + 1):
        hilo_id = f"H-{i:03d}"
        client_name, phone, email, ruc, address = FAKE_CLIENTS[(i - 1) % len(FAKE_CLIENTS)]

        # 1 a 3 casos por hilo (promedio ~1.88 -> ~470 casos en 250 hilos)
        r_val = rng.random()
        n_cases = 1 if r_val < 0.35 else (2 if r_val < 0.80 else 3)

        cur_dt = base_start + timedelta(days=(i % 180), hours=rng.randint(0, 8), minutes=rng.randint(0, 50))
        wa_lines = ["05/01/2026, 09:00 - Los mensajes y las llamadas están cifrados de extremo a extremo."]
        msg_idx = 0

        for c in range(1, n_cases + 1):
            case_id = f"{hilo_id}-C{c:02d}"
            total_cases += 1
            case_msgs, end_dt = _generate_case_messages(
                rng=rng,
                start_dt=cur_dt,
                client_name=client_name,
                phone=phone,
                email=email,
                ruc=ruc,
                address=address,
                case_id=case_id,
                include_pii=(c == 1),
            )
            for k, (ts, sender, text, act) in enumerate(case_msgs):
                wa_lines.append(f"{_fmt_wa(ts)} - {sender}: {text}")
                resource = "Operador" if sender == "Brandimp" else "Cliente"
                gt_rows.append([
                    hilo_id,
                    msg_idx,
                    f"{ts.isoformat()}-05:00",
                    resource,
                    1 if k == 0 else 0,
                    case_id,
                    act.value,
                    "corpus_sintetico_brandimp",
                ])
                msg_idx += 1
                total_msgs += 1

            # Recompra rápida (2 a 6 horas después) en 55% de recompras para desafiar corte 24h
            if rng.random() < 0.55:
                cur_dt = end_dt + timedelta(hours=rng.randint(2, 6))
            else:
                cur_dt = end_dt + timedelta(days=rng.randint(3, 25), hours=rng.randint(1, 6))

        (raw_dir / f"{hilo_id}.txt").write_text("\n".join(wa_lines) + "\n", encoding="utf-8")

    with gt_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "hilo_id",
            "msg_idx",
            "timestamp_real",
            "resource_real",
            "inicio_caso",
            "case_id_real",
            "activity_real",
            "observacion",
        ])
        writer.writerows(gt_rows)

    return n_threads, total_cases, total_msgs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generador de corpus sintético realista Brandimp")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw_private"))
    parser.add_argument("--gt-csv", type=Path, default=Path("data/ground_truth/ground_truth.csv"))
    parser.add_argument("--threads", type=int, default=250)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    n_t, n_c, n_m = generate_synthetic_corpus(args.raw_dir, args.gt_csv, n_threads=args.threads, seed=args.seed)
    print(f"Corpus sintético generado: {n_t} hilos, {n_c} casos, {n_m} mensajes -> {args.raw_dir} y {args.gt_csv}")


if __name__ == "__main__":
    main()
