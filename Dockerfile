FROM python:3.11-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY scripts scripts
ARG CV_WEIGHTS_URL="https://github.com/Antidote-k/tunnel-defect-inspection/releases/download/v1.1.0/cv-weights.zip"
RUN if [ -n "$CV_WEIGHTS_URL" ]; then python scripts/download_cv_weights.py --url "$CV_WEIGHTS_URL"; fi

COPY . .
ENV PORT=8080 HOST=0.0.0.0 APP_MODE=full
EXPOSE 8080
CMD ["python", "webapp/app.py"]
