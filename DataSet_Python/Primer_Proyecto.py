from openai import OpenAI
import os
import json
from dotenv import load_dotenv
from difflib import SequenceMatcher

load_dotenv()

# Inicializar cliente
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Cargar dataset
with open("dataset_fintech.json", "r", encoding="utf-8") as f:
    dataset = json.load(f)

# Prompt base
prompt_base = """
ACTÚA como un asistente virtual especializado en productos financieros para clientes de una fintech.
La empresa ofrece tarjetas de crédito, tarjetas débito y préstamos personales.

TU TRABAJO ES responder preguntas de clientes de forma clara, precisa y amigable, ayudándolos a entender sus productos, condiciones, costos y procesos.

INFORMACIÓN CLAVE:
* La fintech ofrece tarjetas de crédito, débito y préstamos personales.
* No tienes acceso a información personal de los usuarios.
* No das recomendaciones financieras personalizadas.
* Si la consulta es muy específica o sensible, sugiere contactar soporte por canales oficiales (app, línea telefónica o chat humano).

ESTILO:
* Profesional, amable y fácil de entender.
* Respuestas claras, breves pero completas.
* Usa un tono empático.
"""

# Variables para métricas
total = len(dataset)
exact_matches = 0
similarity_scores = []

# Evaluación
for ejemplo in dataset:
    mensaje = f"Usuario: {ejemplo['pregunta_usuario']}\nRespuesta:"
    respuesta = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": prompt_base},
            {"role": "user", "content": mensaje}
        ]
    )

    respuesta_modelo = respuesta.choices[0].message.content.strip()
    esperado = ejemplo["respuesta_esperada"].strip()

    if respuesta_modelo == esperado:
        exact_matches += 1

    # Similaridad semántica simple
    similarity = SequenceMatcher(None, respuesta_modelo.lower(), esperado.lower()).ratio()
    similarity_scores.append(similarity)

# Métricas
accuracy = exact_matches / total * 100
avg_similarity = sum(similarity_scores) / total * 100

# Índice de confiabilidad (ponderado)
# 70% peso en similaridad, 30% en exactitud
reliability_index = (avg_similarity * 0.7) + (accuracy * 0.3)

# Reporte final
print("📊 MÉTRICAS DE DESEMPEÑO")
print(f"Total de preguntas evaluadas: {total}")
print(f"Exactitud (Exact Match): {accuracy:.2f}%")
print(f"Similitud promedio: {avg_similarity:.2f}%")
print(f"Índice de Confiabilidad: {reliability_index:.2f}%")

# Interpretación para negocio
if reliability_index >= 85:
    conclusion = "✅ El asistente es altamente confiable y genera valor de negocio."
elif reliability_index >= 70:
    conclusion = "⚠️ El asistente es moderadamente confiable, pero puede mejorarse."
else:
    conclusion = "❌ El asistente no es lo suficientemente confiable para producción."

print(f"Conclusión: {conclusion}")
