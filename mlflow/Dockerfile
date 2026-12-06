FROM python:3.11-slim

RUN pip install --no-cache-dir \
    mlflow==3.11.1 \
    boto3==1.34.144

EXPOSE 5000

CMD mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri sqlite:////mlflow/data/mlflow.db \
    --default-artifact-root s3://mlflow/