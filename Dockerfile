FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/models
ENV SENTENCE_TRANSFORMERS_HOME=/app/models

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

#RUN pip install --no-cache-dir --upgrade pip && \
#pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
#pip install --no-cache-dir --index-url https://pytorch.org torch && \
#pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir --upgrade pip --root-user-action=ignore && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install --no-cache-dir -r requirements.txt
COPY . .

RUN mkdir -p /app/data /app/models /app/vector_db /app/mlflow_data

EXPOSE 8501 5000

CMD ["bash", "-c", "python ingest.py && streamlit run app.py --server.port=8501 --server.address=0.0.0.0"]
#CMD ["bash", "-c", "python ingest.py && mlflow ui --backend-store-uri sqlite:///mlflow_data/mlflow.db --host 0.0.0.0 --port 5000 & streamlit run app.py --server.port=8501 --server.address=0.0.0.0"]
#CMD ["bash", "-c", "python ingest.py && mlflow server --backend-store-uri sqlite:///mlflow_data/mlflow.db --host 0.0.0.0 --port 5000 --allowed-hosts '*' > /app/mlflow_data/mlflow.log 2>&1 & sleep 3 && streamlit run app.py --server.port=8501 --server.address=0.0.0.0"]
