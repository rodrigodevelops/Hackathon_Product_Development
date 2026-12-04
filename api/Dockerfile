# Imagen de la API. Se construye desde la raíz del repositorio (ver docker-compose.yml)
# para poder copiar también contracts/, donde viven los modelos de Pydantic compartidos.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

# Primero las dependencias: si solo cambia el código, Docker reutiliza esta capa.
COPY api/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY contracts/ ./contracts/
COPY api/ ./api/

# No correr como root dentro del contenedor.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
