FROM python:3.11-slim

# Pure standard-library service: no pip dependencies, tiny image and RSS.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=8000 \
    EXTRA_PORTS=8080,5000

WORKDIR /app

COPY server.py /app/server.py

# Primary API port is 8000; the process also answers on 8080/5000 inside
# the container for clients sharing the Compose network.
EXPOSE 8000 8080 5000

HEALTHCHECK --interval=5s --timeout=5s --start-period=3s --retries=24 \
    CMD python3 -I -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["python3", "-I", "/app/server.py"]
