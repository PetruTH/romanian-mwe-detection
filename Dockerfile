FROM python:3.11-slim

WORKDIR /app

# Install only flask (lightweight for annotation-only mode)
RUN pip install --no-cache-dir flask

# Copy application code
COPY app.py .
COPY outputs/vid_golden/golden_vid_simplifications.jsonl outputs/vid_golden/

# Annotations volume mount point
RUN mkdir -p outputs/annotations

EXPOSE 5000

CMD ["python", "app.py", "--annotation-only", "--host", "0.0.0.0", "--port", "5000"]
