FROM python:3.9-slim

WORKDIR /app

# Install system dependencies for EasyOCR and SSL
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    libgl1 \
    openssl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python packages
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Create startup script that generates SSL certs if needed
RUN printf '#!/bin/bash\n\
# Generate SSL certificates if they do not exist\n\
if [ ! -f /app/ssl/cert.pem ] || [ ! -f /app/ssl/key.pem ]; then\n\
    echo "🔐 Generating self-signed SSL certificates..."\n\
    mkdir -p /app/ssl\n\
    openssl req -x509 -newkey rsa:4096 -nodes \\\n\
        -keyout /app/ssl/key.pem \\\n\
        -out /app/ssl/cert.pem \\\n\
        -days 3650 \\\n\
        -subj "/CN=localhost"\n\
    echo "✅ SSL certificates generated"\n\
fi\n\
\n\
# Start uvicorn with or without SSL\n\
if [ "$HTTPS_ONLY" = "true" ]; then\n\
    echo "🚀 Starting with HTTPS on port 8000..."\n\
    exec uvicorn main:app --host 0.0.0.0 --port 8000 \\\n\
        --ssl-keyfile /app/ssl/key.pem \\\n\
        --ssl-certfile /app/ssl/cert.pem\n\
else\n\
    echo "🚀 Starting with HTTP on port 8000..."\n\
    exec uvicorn main:app --host 0.0.0.0 --port 8000\n\
fi\n' > /entrypoint.sh && chmod +x /entrypoint.sh

EXPOSE 8000

ENTRYPOINT ["/entrypoint.sh"]