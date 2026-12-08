FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY fraudshield/ ./fraudshield/
COPY static/ ./static/
COPY fast_api.py .
# models/ must contain xgboost.pkl, encoder.pkl and metadata.json
# (run the DVC pipeline or `dvc pull` before building).
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "fast_api:app", "--host", "0.0.0.0", "--port", "8000"]
