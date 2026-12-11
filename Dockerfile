# Dockerfile for the Hybrid RAG Pipeline API service.
#
# Uses python:3.12-slim so prebuilt faiss-cpu / numpy wheels install cleanly
# without compiling C++/SWIG extensions from source. The local Fedora 45 host
# continues to run Python 3.15.2 in its .venv.
FROM python:3.12-slim

WORKDIR /app

# System dependencies for faiss-cpu / numpy wheel runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libopenblas0 \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (cache layer).
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application code.
COPY src ./src
COPY frontend ./frontend
COPY data ./data
COPY .env ./.env
COPY test.pdf ./test.pdf

# Default embedding points to host Ollama via docker gateway.
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434
ENV OLLAMA_EMBEDDING_MODEL=dengcao/Qwen3-Embedding-0.6B:Q8_0
ENV PORT=8000

EXPOSE 8000

CMD ["python", "-m", "src.api.main"]
