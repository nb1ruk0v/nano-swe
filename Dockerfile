FROM python:3.14-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 agent \
    && mkdir /workspace && chown agent:agent /workspace

RUN pip install --no-cache-dir \
    numpy \
    pandas \
    scipy \
    scikit-learn \
    matplotlib \
    lightgbm \
    xgboost \
    "catboost==1.2.10"

COPY agents.toml /opt/nano-mle/agents.toml

USER agent

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV HOME=/tmp

WORKDIR /workspace

CMD ["sleep", "infinity"]
