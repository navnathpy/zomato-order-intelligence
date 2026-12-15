FROM python:3.12-slim

WORKDIR /app

# Install dependencies first to cache the pip layer
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy application code, models, prompts, and reference lookup data
COPY src/ ./src/
COPY app/ ./app/
COPY guardrails/ ./guardrails/
COPY mlops/ ./mlops/
COPY models/ ./models/
COPY prompts/ ./prompts/
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/help_center.json ./data/help_center.json

RUN mkdir -p /app/logs /app/chroma_store

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]