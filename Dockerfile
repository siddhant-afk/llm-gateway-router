FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run without root access. /data is the only place the gateway writes to.
RUN useradd --system gateway && install -d -o gateway /data
USER gateway

ENV DATABASE_URL=sqlite+aiosqlite:////data/gateway.db

EXPOSE 8000

HEALTHCHECK --interval=60s --timeout=3s --start-period=20s --start-interval=1s \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)"]

# exec lets uvicorn receive stop signals directly.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn main:app --host 0.0.0.0 --port 8000"]
