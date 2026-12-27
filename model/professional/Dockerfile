# Build from the folder model: docker build -f professional/Dockerfile -t digit-reader .
FROM python:3.13-slim
RUN pip install --no-cache-dir fastapi numpy onnxruntime prometheus-client uvicorn && useradd --create-home app
WORKDIR /app
COPY reader.py professional/service.py professional/champion.onnx ./
ENV MODEL_FILE=/app/champion.onnx
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/ready')"
CMD ["uvicorn", "service:app", "--host", "0.0.0.0"]
