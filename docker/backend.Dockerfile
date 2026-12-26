FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY backend /app/backend
COPY ml /app/ml
COPY agent /app/agent
COPY models /app/models
COPY knowledge_base /app/knowledge_base
COPY reports /app/reports

ENV PYTHONPATH=/app:/app/backend
EXPOSE 8000

CMD ["sh", "-c", "cd /app/backend && alembic upgrade head && python -m app.seed --demo-user && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
