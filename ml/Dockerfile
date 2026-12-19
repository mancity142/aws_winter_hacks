# Clear Air Window nightly MLOps job (Member B, deliverable B5)
# Also used as the custom image for the SageMaker AI training stretch job,
# which overrides the entrypoint with: python -m jobs.train
# Build:  docker build -t airwindow-nightly ml
# Run:    docker run --rm -e DATASET_BUCKET=... -e MODELS_BUCKET=... -e DYNAMO_TABLE=AirWindow airwindow-nightly
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NIGHTLY_MODE=aws \
    PYTHONPATH=/app

WORKDIR /app

# libgomp1 is required by LightGBM's shared library on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY airwindow_ml ./airwindow_ml
COPY jobs ./jobs
COPY lambdas ./lambdas
COPY configs ./configs
COPY entrypoint.py ./
RUN pip install --no-cache-dir --no-deps .

# The container starts as root, fixes ownership of the SageMaker mounts and then
# drops to the unprivileged nightly user (see entrypoint.py). SageMaker overrides
# the entrypoint with "python -m jobs.train" and keeps root so it can write to the
# root-owned /opt/ml/model mount.
RUN useradd --create-home --uid 10001 nightly \
    && mkdir -p /opt/ml/input/data /opt/ml/model /opt/ml/output/data \
    && chown -R nightly:nightly /opt/ml
ENTRYPOINT ["python", "/app/entrypoint.py"]

CMD ["python", "-m", "jobs.nightly", "--mode", "aws"]
