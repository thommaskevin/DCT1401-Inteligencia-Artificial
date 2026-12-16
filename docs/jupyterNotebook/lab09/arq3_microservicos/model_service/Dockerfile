# Imagem enxuta do serviço de modelo
FROM python:3.12-slim

# Não gera .pyc e não faz buffer do stdout (logs aparecem em tempo real no docker logs)
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

# Copiar requirements ANTES do código aproveita o cache de camadas do Docker:
# se só o código mudar, as dependências não são reinstaladas.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Boa prática: não rodar como root
RUN useradd -m appuser
USER appuser

EXPOSE 9000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "9000"]
