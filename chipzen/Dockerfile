# poker-dl v2 for Chipzen. Standard build, for a machine that can pull from Docker Hub:
#   docker build --platform linux/amd64 -t poker-dl:v2 .
#   docker save poker-dl:v2 | gzip > poker-dl-v2.tar.gz
# (tools/build_chipzen_image.sh builds the same image without any registry access.)
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BOT_DATA_DIR=/bot/data HOME=/tmp
WORKDIR /bot
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && find /usr/local/lib/python3.12 -type d -name tests -exec rm -rf {} + 2>/dev/null || true
COPY bot.py pokercore.py /bot/
COPY data /bot/data
RUN groupadd --system --gid 10001 bot && \
    useradd --system --uid 10001 --gid bot --home-dir /bot --shell /usr/sbin/nologin bot && \
    chown -R bot:bot /bot && \
    find / -xdev -perm /6000 -type f -exec chmod a-s {} +
USER 10001
ENTRYPOINT ["python", "-u", "/bot/bot.py"]
