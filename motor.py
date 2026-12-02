import numpy as np
import tensorflow as tf
import json
import copy
from pathlib import Path


BASE = Path(__file__).resolve().parent

cnn_final = tf.keras.models.load_model(
    BASE / "cnn_seleccionada.keras",
    compile=False
)

lstm_final = tf.keras.models.load_model(
    BASE / "lstm_seleccionada.keras",
    compile=False
)

with open(
    BASE / "reglas_mejoradas.json",
    encoding="utf-8"
) as archivo:

    reglas_mejoradas = json.load(archivo)

textos_recomendaciones = {'verificar_temperatura': 'Verificar los registros de temperatura.', 'verificar_vibracion': 'Verificar los registros de vibración.', 'recomendar_inspeccion': 'Solicitar una inspección técnica del equipo.', 'recomendar_revision_modelos': 'Revisar las condiciones asociadas a las clasificaciones neuronales.', 'revisar_discrepancia_modelos': 'Revisar las fuentes de información y las clasificaciones discrepantes.', 'completar_informacion': 'Completar la información disponible y solicitar revisión técnica.', 'continuar_monitoreo': 'Mantener el monitoreo habitual, sujeto a validación técnica.'}

def clasificar_entrada(modelo, dato):

    if dato is None:
        return None, None

    entrada = np.expand_dims(
        dato, axis=0
    )

    salida = float(
        modelo.predict(
            entrada,
            verbose=0
        )[0, 0]
    )

    if salida >= 0.5:

        clasificacion = "Posible anomalia"

    else:

        clasificacion = "Normal"

    return clasificacion, salida


def construir_hechos(
    resultado_cnn,
    resultado_lstm,
    alerta_temperatura=None,
    alerta_vibracion=None
):

    hechos_n4 = set()

    if alerta_temperatura is True:

        hechos_n4.add(
            "alerta_temperatura"
        )

    elif alerta_temperatura is False:

        hechos_n4.add(
            "sin_alerta_temperatura"
        )

    else:

        hechos_n4.add(
            "temperatura_sin_datos"
        )

    if alerta_vibracion is True:

        hechos_n4.add(
            "alerta_vibracion"
        )

    elif alerta_vibracion is False:

        hechos_n4.add(
            "sin_alerta_vibracion"
        )

    else:

        hechos_n4.add(
            "vibracion_sin_datos"
        )

    equivalencias = {
        "Normal": "normal",
        "Posible anomalia": "posible_anomalia",
        "Posible anomalía": "posible_anomalia"
    }

    hechos_n4.add(
        "cnn_" + equivalencias.get(
            resultado_cnn,
            "sin_datos"
        )
    )

    hechos_n4.add(
        "lstm_" + equivalencias.get(
            resultado_lstm,
            "sin_datos"
        )
    )

    return hechos_n4


def inferencia_adelante(hechos_iniciales, reglas):
    conocidos = set(hechos_iniciales)
    explicaciones = []

    cambio = True

    while cambio:
        cambio = False

        for regla in reglas:
            condiciones = set(regla["condiciones"])
            conclusion = regla["conclusion"]

            if (
                condiciones.issubset(conocidos)
                and conclusion not in conocidos
            ):
                conocidos.add(conclusion)

                explicaciones.append({
                    "regla": regla["id"],
                    "conclusion": conclusion
                })

                cambio = True

    return conocidos, explicaciones


def seleccionar_reglas(hechos, reglas):
    aplicables = []

    for regla in reglas:
        condiciones = set(regla["condiciones"])

        if condiciones.issubset(hechos):
            aplicables.append(regla)

    aplicables.sort(
        key=lambda regla: (
            regla["prioridad"],
            len(regla["condiciones"])
        ),
        reverse=True
    )

    return aplicables


def generar_recomendacion(
    conclusiones,
    historial,
    base_reglas
):

    reglas_activadas = {
        paso["regla"]
        for paso in historial
    }

    aplicables = seleccionar_reglas(
        conclusiones,
        base_reglas
    )

    activadas = [
        regla for regla in aplicables
        if regla["id"] in reglas_activadas
    ]

    if not activadas:

        return (
            "Sin recomendación específica. Solicitar revisión humana.",
            None
        )

    principal = activadas[0]

    recomendacion = textos_recomendaciones.get(
        principal["conclusion"],
        principal["conclusion"]
    )

    return recomendacion, principal["id"]


def sistema_inteligente(
    imagen,
    secuencia,
    alerta_temperatura=None,
    alerta_vibracion=None,
    identificador="Motor industrial A"
):

    clase_cnn, valor_cnn = clasificar_entrada(
        cnn_final,
        imagen
    )

    clase_lstm, valor_lstm = clasificar_entrada(
        lstm_final,
        secuencia
    )

    hechos_sistema = construir_hechos(
        clase_cnn,
        clase_lstm,
        alerta_temperatura,
        alerta_vibracion
    )

    conclusiones, historial = inferencia_adelante(
        hechos_sistema,
        reglas_mejoradas
    )

    recomendacion, regla_principal = (
        generar_recomendacion(
            conclusiones,
            historial,
            reglas_mejoradas
        )
    )

    etiquetas_presentacion = {
        "Normal": "Normal",
        "Posible anomalia": "Posible anomalía",
        None: "Sin datos"
    }

    registro = {
        "Equipo": identificador,

        "Clasificación CNN":
            etiquetas_presentacion[clase_cnn],

        "Salida CNN": valor_cnn,

        "Clasificación LSTM":
            etiquetas_presentacion[clase_lstm],

        "Salida LSTM": valor_lstm,

        "Hechos":
            sorted(hechos_sistema),

        "Conclusiones":
            sorted(
                conclusiones - hechos_sistema
            ),

        "Reglas aplicadas":
            [
                paso["regla"]
                for paso in historial
            ],

        "Regla principal":
            regla_principal,

        "Recomendación":
            recomendacion,

        "Estado":
            "Pendiente de validación técnica",

        "Origen":
            "Escenario educativo simulado"
    }

    return registro


