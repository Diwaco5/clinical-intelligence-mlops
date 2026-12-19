FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir fastapi uvicorn pydantic numpy pandas joblib scikit-learn sentence-transformers faiss-cpu && \
    pip install --no-cache-dir torch --index-url https://pytorch.org

COPY src/ ./src/
COPY artifacts/ ./artifacts/ 2>/dev/null || true

EXPOSE 8080

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8080"]
