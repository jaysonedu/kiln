FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/tmp/hf

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data
COPY configs ./configs
COPY ui ./ui
COPY docs ./docs

RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install .

EXPOSE 8000

CMD ["python", "-m", "kiln", "serve", "--host", "0.0.0.0", "--port", "8000", "--config", "configs/demo.yaml"]
