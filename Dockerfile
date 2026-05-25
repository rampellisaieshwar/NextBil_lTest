# Use a lightweight official Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Set environment variables to prevent Python from writing pyc files and buffering stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# Copy requirements file and install python packages
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code, scripts, models folder, and sample data
COPY src/ ./src/
COPY data/ ./data/
COPY scripts/ ./scripts/
COPY models/ ./models/

# Run the training script during the build process so the model binary is pre-packaged
RUN python scripts/train.py

# Expose the API port
EXPOSE 8000

# Command to run the FastAPI app
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]
