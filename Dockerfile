FROM python:3.10-slim

WORKDIR /app

# Install system dependencies needed for scientific libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data required by text cleaner and feature extractor
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('averaged_perceptron_tagger'); nltk.download('wordnet')"

# Copy project files
COPY . .

# Set environment variables
ENV PYTHONPATH=/app
ENV MODELS_DIR=/app/models
ENV PORT=7860

# Expose API port
EXPOSE 7860

# Start Flask API
CMD ["python", "src/api/app.py"]
