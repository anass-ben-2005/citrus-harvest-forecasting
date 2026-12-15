# Batch ML pipeline image. No private data inside: mount data and outputs at run time.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app

COPY requirements.lock ./
# runtime image: no test / lint tools
RUN grep -vE "^(#|pytest|ruff)" requirements.lock > requirements.runtime.txt \
    && pip install --no-cache-dir -r requirements.runtime.txt

COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY data/sample ./data/sample

# non-root user; /app/outputs and /data are the places to mount
RUN useradd --create-home --uid 1000 citrus && mkdir -p /app/outputs /app/reports /app/models /app/mlruns /data \
    && chown -R citrus:citrus /app /data
USER citrus

# `docker run IMAGE` runs the synthetic demo; `docker run IMAGE citrus.predict --config ...` runs another command
ENTRYPOINT ["python", "-m"]
CMD ["citrus.run", "--config", "configs/demo.yaml"]
