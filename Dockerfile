FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY detect_emotion_service/ ./detect_emotion_service/
COPY models/ ./models/

RUN adduser --disabled-password --gecos '' appuser && chown -R appuser /app
USER appuser

ENV MODEL_CACHE_DIR=/app/models
ENV MODEL_PATH=/app/models/emotion-ferplus-8.onnx

EXPOSE 8080
CMD ["uvicorn", "detect_emotion_service.server:app", "--host", "0.0.0.0", "--port", "8080"]
