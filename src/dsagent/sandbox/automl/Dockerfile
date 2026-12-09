# syntax=docker/dockerfile:1
# Image for the AutoGluon reference baseline (weeks 5-6). Separate from the agent's image
# because AutoGluon 1.6 needs pandas < 2.4 and pyarrow < 25, while the agent's image pins
# pandas 3.1. Only tree models are installed (LightGBM, CatBoost, XGBoost, sklearn's RF/XT):
# no torch, so the image stays small and CPU-only. Runs with no network, like the sandbox.
FROM python:3.12-slim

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
        "autogluon.tabular[lightgbm,catboost,xgboost]==1.6.3" \
        "pandas>=2.3,<2.4" \
        "numpy==2.5.5" \
        "scikit-learn==1.9.1" \
        "lightgbm==4.7.0"

RUN useradd --uid 10001 --create-home sandbox
USER sandbox
WORKDIR /work
ENV PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp HOME=/tmp
