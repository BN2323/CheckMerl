# Backend API only (the website is hosted separately, e.g. on Vercel).
FROM python:3.14-slim
WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt
COPY src/__init__.py src/features.py src/get_data.py src/
COPY backend/__init__.py backend/main.py backend/detector.py backend/
COPY app/config.json app/
COPY models/v2_logreg.joblib models/
COPY reports/v2_results.csv reports/
RUN useradd --create-home appuser
USER appuser
# Render sets PORT itself; 8000 is the local default.
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
