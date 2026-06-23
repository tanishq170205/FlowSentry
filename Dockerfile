FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY config.yaml mlflow_config.yaml ./
COPY dashboard ./dashboard
RUN mkdir -p data/raw data/processed data/feedback artifacts
EXPOSE 8000
CMD ["uvicorn", "flowsentry.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]

