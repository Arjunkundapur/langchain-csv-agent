FROM python:3.13-slim
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY api.py rag.py csv_tools.py sample.csv ./
USER 10001:10001
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
