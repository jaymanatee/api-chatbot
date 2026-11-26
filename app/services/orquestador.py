import json

from pydantic import ValidationError

from app.schemas.chat import ChatSalida, HerramientaUsada
from app.schemas.prestamo import PrestamoEntrada
from app.services.modelo import predecir

NOMBRE_TOOL = "calcular_riesgo_impago"
MAX_VUELTAS = 4

SISTEMA = (
    "Eres un asistente de riesgo de un banco. Cuando tengas todos los datos de una solicitud de "
    "prestamo, llama a la herramienta calcular_riesgo_impago. Si falta algun dato, pidelo. "
    "Nunca inventes valores. Responde en espanol y de forma breve."
)


def leer_argumentos(texto):
    """YA HECHO: convierte el texto JSON de la tool en dict ({} si no es JSON valido)."""
    try:
        datos = json.loads(texto)
    except (json.JSONDecodeError, TypeError):
        return {}
    if isinstance(datos, dict):
        return datos
    return {}


def definir_tool():
    """Definición de la tool en formato OpenAI. Los parámetros salen de PrestamoEntrada,
    así el contrato está escrito en un solo sitio."""
    return {
        "type": "function",
        "function": {
            "name": NOMBRE_TOOL,
            "description": "Calcula la probabilidad de impago de una solicitud de préstamo "
            "y la decisión (aprobar, revisar o rechazar).",
            "parameters": PrestamoEntrada.model_json_schema(),
        },
    }


def ejecutar_tool(nombre, argumentos_json):
    """Ejecuta la tool. Nunca lanza excepciones: devuelve siempre un dict con "ok"."""
    if nombre != NOMBRE_TOOL:
        return {"ok": False, "error": f"Herramienta desconocida: {nombre}"}

    try:
        datos = json.loads(argumentos_json)
    except (json.JSONDecodeError, TypeError):
        return {"ok": False, "error": "Los argumentos no son un JSON válido"}

    try:
        entrada = PrestamoEntrada.model_validate(datos)
    except ValidationError as error:
        # El texto del error dice qué campo falla, así el LLM puede corregirse o pedir el dato
        return {"ok": False, "error": str(error)}

    prediccion = predecir(entrada)
    return {"ok": True, **prediccion.model_dump()}


def responder(mensajes, llm):
    """Bucle: LLM -> (tool -> LLM)* -> texto final. Como mucho MAX_VUELTAS llamadas al LLM."""
    historial = [{"role": "system", "content": SISTEMA}]
    historial += [m.model_dump() for m in mensajes]
    herramientas = [definir_tool()]
    herramienta_usada = None

    for _ in range(MAX_VUELTAS):
        respuesta = llm.completar(historial, herramientas)
        llamadas = respuesta.get("tool_calls")

        if not llamadas:
            # El LLM contesta con texto: hemos terminado
            return ChatSalida(respuesta=respuesta.get("content") or "", herramienta=herramienta_usada)

        # El LLM pide una (o varias) tools: guardamos su mensaje y ejecutamos cada una
        historial.append(respuesta)
        for llamada in llamadas:
            nombre = llamada["function"]["name"]
            argumentos = llamada["function"]["arguments"]
            resultado = ejecutar_tool(nombre, argumentos)
            herramienta_usada = HerramientaUsada(
                nombre=nombre, argumentos=leer_argumentos(argumentos), resultado=resultado
            )
            historial.append(
                {"role": "tool", "tool_call_id": llamada["id"], "content": json.dumps(resultado)}
            )

    # Si llegamos aquí el LLM no ha terminado en MAX_VUELTAS: cortamos para no quedarnos en bucle
    return ChatSalida(
        respuesta="No he podido completar el cálculo. ¿Puedes revisar los datos de la solicitud?",
        herramienta=herramienta_usada,
    )
