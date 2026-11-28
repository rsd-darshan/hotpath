FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY hotpath ./hotpath

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --no-deps . \
    && pip install --no-cache-dir numpy starlette uvicorn httpx pydantic \
    && mkdir -p /tmp/hotpath_data && chmod 777 /tmp/hotpath_data

ENV HOTPATH_DEMO_MODE=1
ENV HOTPATH_AUTO_DEMO=1
ENV HOTPATH_PUBLIC_DEMO_ISOLATION=1
ENV HOTPATH_ALLOW_MOCK=1
ENV HOTPATH_DATA_DIR=/tmp/hotpath_data
ENV HOTPATH_FRAME_OPTIONS=NONE
ENV PORT=7860

EXPOSE 7860
CMD ["python", "-m", "hotpath.cli", "serve", "--demo", "--host", "0.0.0.0", "--port", "7860", "--data-dir", "/tmp/hotpath_data"]
