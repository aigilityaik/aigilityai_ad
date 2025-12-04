FROM python:3.11.2-slim

WORKDIR /usr/src/app

# Install system dependencies for building Python packages with C extensions
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY . .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# AD UI does not require wkhtmltopdf/Xvfb stack; keep image slim and fast

EXPOSE 5001

CMD ["python", "app.py"]


