
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import numpy as np
import time

from motor import sistema_inteligente

app = FastAPI(
    title="Sistema inteligente de monitoreo industrial",
    description="Prototipo educativo de IA híbrida",
    version="1.0.0"
)


class SolicitudAnalisis(BaseModel):

    equipo: str = "Motor industrial A"

    imagen: Optional[
        list[list[list[float]]]
    ] = None

    secuencia: Optional[
        list[list[float]]
    ] = None

    alerta_temperatura: Optional[bool] = None

    alerta_vibracion: Optional[bool] = None


@app.get("/")
def inicio():

    return {
        "servicio": "Monitoreo industrial",
        "version": "1.0.0",
        "estado": "Activo"
    }


@app.get("/salud")
def verificar_servicio():

    return {
        "estado": "Disponible",
        "modelos": "Cargados",
        "sistema_experto": "Disponible"
    }


@app.post("/analizar")
def analizar(solicitud: SolicitudAnalisis):

    inicio = time.perf_counter()

    imagen = None
    secuencia = None

    if solicitud.imagen is not None:

        imagen = np.asarray(
            solicitud.imagen,
            dtype=np.float32
        )

        if imagen.shape != (32, 32, 1):

            raise HTTPException(
                status_code=422,
                detail="La imagen debe tener forma 32x32x1"
            )

        if not np.isfinite(imagen).all():

            raise HTTPException(
                status_code=422,
                detail="La imagen contiene valores no válidos"
            )

    if solicitud.secuencia is not None:

        secuencia = np.asarray(
            solicitud.secuencia,
            dtype=np.float32
        )

        if secuencia.shape != (10, 3):

            raise HTTPException(
                status_code=422,
                detail="La secuencia debe tener forma 10x3"
            )

        if not np.isfinite(secuencia).all():

            raise HTTPException(
                status_code=422,
                detail="La secuencia contiene valores no válidos"
            )

    resultado = sistema_inteligente(
        imagen=imagen,
        secuencia=secuencia,
        alerta_temperatura=solicitud.alerta_temperatura,
        alerta_vibracion=solicitud.alerta_vibracion,
        identificador=solicitud.equipo
    )

    resultado["Tiempo de procesamiento (ms)"] = round(
        (time.perf_counter() - inicio) * 1000,
        2
    )

    return resultado
