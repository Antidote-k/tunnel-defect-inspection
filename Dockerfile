FROM python:3.11-slim

WORKDIR /app

# System libraries required by OpenCV / numpy at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps (torch pulled from the CPU wheel index to keep image lean)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.2,<2.6"

# Copy application source (weights/datasets are gitignored and must be mounted/provided)
COPY . .

# App reads PORT from env (default 8080); binds 0.0.0.0
ENV PORT=8080
EXPOSE 8080

CMD ["python", "webapp/app.py"]
