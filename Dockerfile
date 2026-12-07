FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt setup.py ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install -e .

COPY scripts ./scripts
COPY tests ./tests

CMD ["python", "scripts/run_verified_baseline.py"]
