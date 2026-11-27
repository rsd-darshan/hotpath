FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE ./
COPY hotpath ./hotpath
COPY examples ./examples

RUN pip install --no-cache-dir -e .

EXPOSE 8000
VOLUME ["/app/hotpath_data"]

CMD ["hotpath", "serve", "--host", "0.0.0.0", "--port", "8000", "--data-dir", "/app/hotpath_data"]
