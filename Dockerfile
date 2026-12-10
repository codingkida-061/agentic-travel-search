# The B2B Portal assistant API (prv.api.server, portal mode). See portal-assistant/DEPLOY.md.
#
#   docker build -t prv-assistant .
#   docker run --rm -p 8703:8703 -v /srv/prv/interim:/app/data/interim:ro \
#     -e PRV_PORTAL_URL=http://portal-backend:8000 prv-assistant
#
# The offer store (data/interim) is company data: it is mounted at run time, never copied into the image.
# The reference files (airports, nearby airports) belong to the code and are copied in.
FROM python:3.12-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.12.0 /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PRV_MODE=portal \
    PRV_HOST=0.0.0.0 \
    PRV_PORT=8703 \
    PRV_DATA_DIR=/app/data

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY data/reference ./data/reference
RUN uv sync --frozen --no-dev

RUN useradd --create-home --uid 10001 prv
USER prv

EXPOSE 8703
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD ["/app/.venv/bin/python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8703/api/health', timeout=4)"]
CMD ["/app/.venv/bin/python", "-m", "prv.api.server"]
