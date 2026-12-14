FROM python:3.12-slim

WORKDIR /app

# Install minimal headless OpenCV + ONNX Runtime
COPY requirements-render.txt .
RUN pip install --no-cache-dir -r requirements-render.txt

# Copy app and ultra-small quantized ONNX model (best_int8.onnx ~3 MB)
COPY local/ ./local/
COPY models/best_int8.onnx models/best.onnx models/model_meta.json ./models/

ENV LOW_RAM=1
ENV PORT=10000
EXPOSE 10000

CMD ["python", "-u", "local/web_app.py"]
