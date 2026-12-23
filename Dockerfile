# Turn the original Keras weights into an ONNX model. Only the model file is kept, so none of
# this stage ends up in the final image.
FROM python:3.12-slim AS model

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore

WORKDIR /build
COPY requirements-convert.txt .
RUN pip install -r requirements-convert.txt

ARG WEIGHTS_URL=https://github.com/bhky/opennsfw2/releases/download/v0.1.0/open_nsfw_weights.h5
ARG WEIGHTS_SHA256=14ca261f48bdd88c1eecba96a761bd1579b523adae1b749b0a4ffd8b7ed8babe
RUN python -c "import hashlib, sys, urllib.request; \
urllib.request.urlretrieve(sys.argv[1], 'weights.h5'); \
digest = hashlib.sha256(open('weights.h5', 'rb').read()).hexdigest(); \
sys.exit(0 if digest == sys.argv[2] else 'weights checksum mismatch: ' + digest)" \
    "$WEIGHTS_URL" "$WEIGHTS_SHA256"

COPY tools/convert_to_onnx.py .
RUN python convert_to_onnx.py weights.h5 open_nsfw.onnx


FROM python:3.12-slim

# MALLOC_ARENA_MAX: with a memory pool per thread, freed memory piled up slowly instead of
# going back to the system
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    MALLOC_ARENA_MAX=1 \
    OPENNSFW2_ONNX=/opt/opennsfw2/open_nsfw.onnx

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Baked in, so a container start never depends on downloading it
COPY --from=model /build/open_nsfw.onnx /opt/opennsfw2/open_nsfw.onnx

EXPOSE 8000
