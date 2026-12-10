FROM python:3.11-slim

WORKDIR /app
COPY . /app

ENV PYTHONPATH=/app/src
EXPOSE 8080

CMD ["python3", "-m", "maglev_stator_thrust.cli", "serve", "--host", "0.0.0.0", "--port", "8080"]
