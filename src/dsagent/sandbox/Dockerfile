# syntax=docker/dockerfile:1
# Image the agent's generated code runs in. Versions pinned to match the host env
# so results are reproducible. No network at runtime (enforced by the runner).
FROM python:3.12-slim

# Optional build secret "extra_ca": only needed behind a TLS-intercepting proxy
# (e.g. the cloud dev box). On a normal machine it is absent and ignored.

# libgomp1: OpenMP runtime LightGBM needs.
RUN --mount=type=secret,id=extra_ca,mode=0444 \
    if [ -s /run/secrets/extra_ca ]; then \
        sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources; \
        echo 'Acquire::https::CAInfo "/run/secrets/extra_ca";' > /etc/apt/apt.conf.d/99extra-ca; \
    fi; \
    apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* /etc/apt/apt.conf.d/99extra-ca

RUN --mount=type=secret,id=extra_ca,mode=0444 \
    if [ -s /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install --no-cache-dir \
        numpy==2.5.5 \
        pandas==3.1.2 \
        scipy==1.18.1 \
        scikit-learn==1.9.1 \
        lightgbm==4.7.0 \
        pyarrow==26.0.1

# Unprivileged user; the runner also drops all capabilities.
RUN useradd --uid 10001 --create-home sandbox
USER sandbox
WORKDIR /work
ENV PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp
