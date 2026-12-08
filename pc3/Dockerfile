# Entorno reproducible de la PC3 (CPU). La PC3 importa el código de ../parcial/src,
# así que se construye y se monta desde la raíz del repositorio:
#   docker build -f pc3/Dockerfile -t cc0f4-pc3 .
#   docker run --rm -p 8888:8888 -v "$PWD":/workspace cc0f4-pc3

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface

WORKDIR /workspace

RUN python -m pip install --upgrade pip \
    && python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu

COPY pc3/requirements.txt /tmp/requirements.txt
RUN python -m pip install -r /tmp/requirements.txt \
    && python -m pip check

EXPOSE 8888
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", \
     "--ServerApp.root_dir=/workspace"]
