from fastapi import APIRouter

from app.schemas.prestamo import PrediccionSalida, PrestamoEntrada
from app.services.modelo import predecir

router = APIRouter()


@router.post("/predict", response_model=PrediccionSalida)
def predict(entrada: PrestamoEntrada):
    # FastAPI valida la entrada con Pydantic: si algo está mal devuelve 422 automáticamente
    return predecir(entrada)
