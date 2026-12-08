# Imagen de la API. Se construye desde la raíz del repositorio (ver docker-compose.yml)
# para poder copiar también contracts/, donde viven los modelos de Pydantic compartidos.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Primero las dependencias: si solo cambia el código, Docker reutiliza esta capa.
# LightGBM (el modelo champion) necesita la librería de OpenMP, que la imagen slim no trae.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY contracts/ ./contracts/
# Reglas compartidas con el modelado: alertas calibradas, escenarios y el contexto para el LLM.
# También el código del modelo champion (servir.py y modelos/): como la API ya importa el paquete
# modelado, Python no usaría la copia que trae el modelo y la carga fallaría (modelado.servir).
COPY modelado/__init__.py modelado/alertas.py modelado/alertas.json modelado/escenarios.py modelado/features.py \
     modelado/explicacion.py modelado/servir.py modelado/servicio_pronostico.py ./modelado/
COPY modelado/modelos/__init__.py modelado/modelos/base.py modelado/modelos/lightgbm_global.py ./modelado/modelos/
COPY api/ ./api/

# No correr como root dentro del contenedor.
# La carpeta de la copia de respaldo del modelo (volumen modelo-respaldo) debe ser de appuser.
RUN useradd --create-home appuser && mkdir -p /app/modelo-respaldo && chown appuser /app/modelo-respaldo
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
