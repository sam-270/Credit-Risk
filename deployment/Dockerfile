# ============================================================
# Dockerfile — Credit Risk Assessment & Approval Pipeline
# ============================================================
# Multi-stage build that serves the Streamlit web application.
#
# Build:   docker build -t credit-risk-app .
# Run:     docker run -p 8501:8501 credit-risk-app
#
# Author: Mohammad Sami Kazi
# ============================================================

# ---------- Stage 1: Builder ----------
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc g++ && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ---------- Stage 2: Runtime ----------
FROM python:3.11-slim AS runtime

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY . .

# Create output directories (in case pipeline hasn't been run yet)
RUN mkdir -p data/raw data/processed models outputs/figures outputs/reports

# Streamlit configuration — headless mode, no browser
RUN mkdir -p /root/.streamlit && \
    printf '[server]\nheadless = true\nport = 8501\nenableCORS = false\nenableXsrfProtection = false\n\n[browser]\ngatherUsageStats = false\n' \
    > /root/.streamlit/config.toml

# Expose Streamlit default port
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Entry point — launch Streamlit
ENTRYPOINT ["streamlit", "run", "app/streamlit_app.py", \
            "--server.address=0.0.0.0", \
            "--server.port=8501"]
