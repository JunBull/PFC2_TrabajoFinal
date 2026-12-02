from datetime import datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class CaseSegment(BaseModel):
    case_id: str = Field(description="Identificador del caso: <hilo>-C<nn>")
    start_msg_idx: int = Field(ge=0)
    end_msg_idx: int = Field(ge=0)
    razon_corte: str = Field(
        max_length=200,
        description="Señal discursiva que justifica el inicio del caso",
    )

    @model_validator(mode="after")
    def validar_intervalo(self):
        if self.end_msg_idx < self.start_msg_idx:
            raise ValueError("Intervalo de mensajes inválido")
        return self


class ThreadSegmentationOutput(BaseModel):
    thread_id: str
    segments: list[CaseSegment]


class ActivityType(str, Enum):
    RUIDO = "Ruido_No_Transaccional"
    CONSULTA_CATALOGO = "Consulta_Catalogo"
    SOLICITUD_COTIZACION = "Solicitud_Cotizacion"
    ENVIO_COTIZACION = "Envio_Cotizacion"
    APROBACION_PEDIDO = "Aprobacion_Pedido"
    AVISO_PAGO = "Aviso_Pago"
    CONFIRMACION_PAGO = "Confirmacion_Pago"
    COORDINACION_DESPACHO = "Coordinacion_Despacho"
    CONFIRMACION_ENTREGA = "Confirmacion_Entrega"


class EventRecord(BaseModel):
    case_id: str
    msg_idx: int = Field(ge=0)  # mensaje que completa la intención
    activity: ActivityType
    timestamp: datetime         # ISO 8601 del mensaje original
    resource: Literal["Cliente", "Operador"]


class CaseExtractionOutput(BaseModel):
    case_id: str
    events: list[EventRecord]


def validar_continuidad(seg: ThreadSegmentationOutput, n_msgs: int) -> None:
    """Verifica que los segmentos cubran el hilo sin omisiones ni solapamientos."""
    esperado = 0
    for s in sorted(seg.segments, key=lambda x: x.start_msg_idx):
        if s.start_msg_idx != esperado:
            raise ValueError(f"Omisión o solapamiento en el índice {esperado}")
        esperado = s.end_msg_idx + 1
    if esperado != n_msgs:
        raise ValueError("Los segmentos no cubren la totalidad del hilo")
