"""
API con FastAPI que expone un LLM GRATIS (Ollama, corre local en tu PC)
para sugerir EXCLUSIVAMENTE sitios turísticos entre dos puntos.

Requisitos antes de correr:
    1. Instalar Ollama: https://ollama.com/download
    2. Abrir una terminal y ejecutar: ollama pull llama3.2
    3. Dejar Ollama corriendo (se inicia solo al instalarlo, o
       ejecuta "ollama serve" en otra terminal)

Cómo correr esta API:
    uvicorn main:app --reload

Luego abre en el navegador:
    http://127.0.0.1:8000/docs
"""

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ----------------------------------------------------------------------
# Configuración
# ----------------------------------------------------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"  # modelo gratuito descargado con "ollama pull llama3.2"

app = FastAPI(
    title="API de Sugerencias Turísticas (Gratis - Ollama)",
    description="Expone un LLM local (gratis) que sugiere sitios turísticos entre dos puntos",
    version="1.0.0",
)


# ----------------------------------------------------------------------
# Modelo de datos que recibe la API
# ----------------------------------------------------------------------
class RutaRequest(BaseModel):
    origen: str
    destino: str


# ----------------------------------------------------------------------
# Modelo de datos que devuelve la API
# ----------------------------------------------------------------------
class RutaResponse(BaseModel):
    origen: str
    destino: str
    sugerencias: str


# ----------------------------------------------------------------------
# Endpoint principal
# ----------------------------------------------------------------------
@app.post("/sitios-turisticos", response_model=RutaResponse)
def sugerir_sitios(request: RutaRequest):
    """
    Recibe un punto de origen y un punto de destino,
    y devuelve EXCLUSIVAMENTE sitios turísticos entre esos dos puntos,
    sugeridos por el LLM local (Ollama).
    """
    if not request.origen or not request.destino:
        raise HTTPException(status_code=400, detail="Origen y destino son obligatorios")

    prompt = f"""
    Eres un asistente de turismo. Un usuario viajará por tierra desde
    "{request.origen}" hasta "{request.destino}".

    Sugiere EXCLUSIVAMENTE sitios turísticos (no restaurantes genéricos,
    no gasolineras, no hoteles) que se encuentren en la ruta o cerca de
    ella entre esos dos puntos.

    Responde en español, en una lista clara, con el nombre del sitio y
    una breve descripción de una línea para cada uno. No incluyas nada
    fuera de la lista de sitios turísticos.
    """

    try:
        respuesta = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "stream": False,
            },
            timeout=120,
        )
        respuesta.raise_for_status()
        texto = respuesta.json().get("response", "").strip()

    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="No se pudo conectar con Ollama. Verifica que esté corriendo "
                   "(ejecuta 'ollama serve' en una terminal, o abre la app de Ollama).",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al consultar el LLM: {e}")

    return RutaResponse(
        origen=request.origen,
        destino=request.destino,
        sugerencias=texto,
    )


# ----------------------------------------------------------------------
# Endpoint simple de salud
# ----------------------------------------------------------------------
@app.get("/")
def home():
    return {"mensaje": "API activa (versión gratis con Ollama). Ve a /docs para probar el endpoint."}