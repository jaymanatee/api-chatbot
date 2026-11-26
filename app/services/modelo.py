import joblib

from app.config import MODEL_PATH
from app.schemas.prestamo import PrediccionSalida

# Orden en el que el modelo espera las variables
VARIABLES = [
    "edad",
    "ingresos_mensuales",
    "importe_prestamo",
    "plazo_meses",
    "antiguedad_laboral_anios",
    "impagos_previos",
]

# Se carga UNA sola vez, al importar el módulo (no en cada petición)
modelo = joblib.load(MODEL_PATH)


def decidir(probabilidad):
    if probabilidad < 0.2:
        return "aprobar"
    if probabilidad < 0.5:
        return "revisar"
    return "rechazar"


def predecir(entrada):
    """entrada: PrestamoEntrada ya validada -> PrediccionSalida"""
    fila = [getattr(entrada, variable) for variable in VARIABLES]  # en el orden correcto
    probabilidad = float(modelo.predict_proba([fila])[0][1])
    return PrediccionSalida(probabilidad_impago=probabilidad, decision=decidir(probabilidad))
