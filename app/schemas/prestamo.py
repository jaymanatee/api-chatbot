from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class PrestamoEntrada(BaseModel):
    """Datos de una solicitud de préstamo (lo que recibe el modelo)."""

    # extra="forbid": si llega un campo que no existe (p. ej. el LLM se inventa "color_favorito"), error
    model_config = ConfigDict(extra="forbid")

    edad: int = Field(ge=18, le=75, description="Edad del solicitante en años")
    ingresos_mensuales: float = Field(gt=0, description="Ingresos netos al mes en euros")
    importe_prestamo: float = Field(gt=0, description="Importe solicitado en euros")
    plazo_meses: int = Field(ge=6, le=84, description="Plazo de devolución en meses")
    antiguedad_laboral_anios: int = Field(ge=0, le=50, description="Años en el trabajo actual")
    impagos_previos: int = Field(ge=0, le=20, description="Número de impagos anteriores")

    @field_validator("antiguedad_laboral_anios")
    @classmethod
    def antiguedad_coherente_con_edad(cls, valor, info):
        # info.data tiene los campos ya validados; "edad" va antes, así que ya está ahí
        # (si la edad era inválida no estará, y ese error ya lo da su propio campo)
        edad = info.data.get("edad")
        if edad is not None and valor > edad - 16:
            raise ValueError(
                f"la antigüedad laboral ({valor}) no puede ser mayor que edad - 16 ({edad - 16})"
            )
        return valor


class PrediccionSalida(BaseModel):
    """Lo que devuelve el modelo."""

    probabilidad_impago: float = Field(ge=0, le=1)
    decision: Literal["aprobar", "revisar", "rechazar"]
