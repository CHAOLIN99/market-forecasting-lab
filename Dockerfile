# Candle Compass API (api/) in a container, for running it locally without a Python setup
# or on a host that takes Docker images. Render uses render.yaml instead.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user api/requirements.txt api/requirements.txt
# Runtime dependencies only; pytest is for the test suite.
RUN grep -v '^pytest' api/requirements.txt > /tmp/requirements.txt \
    && pip install --no-cache-dir --user -r /tmp/requirements.txt

COPY --chown=user api ./api
COPY --chown=user kline_model ./kline_model
COPY --chown=user saved_models/kline/model.onnx saved_models/kline/meta.json ./saved_models/kline/

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
