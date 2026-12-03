FROM python:3.12-slim

# Avoids bytecode writes on the read-only rootfs and keeps matplotlib headless and writable in /tmp
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp

RUN pip install --no-cache-dir pandas numpy matplotlib \
    && groupadd -g 1000 sandbox \
    && useradd -u 1000 -g 1000 -m -s /bin/sh sandbox \
    && mkdir -p /workspace \
    && chown 1000:1000 /workspace

USER 1000:1000
WORKDIR /workspace