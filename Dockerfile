FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY nutrition_resolver ./nutrition_resolver
RUN pip install --no-cache-dir ".[bedrock]"

COPY scripts ./scripts
COPY data ./data

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
CMD ["uvicorn", "nutrition_resolver.api:app", "--host", "0.0.0.0", "--port", "8000"]
