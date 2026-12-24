FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
COPY service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    if [ "$(uname -m)" = x86_64 ]; then \
      pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.0; \
    else pip install --no-cache-dir torch==2.7.0; fi
RUN useradd --create-home --uid 10001 solar
COPY alembic.ini .
COPY eda/decompositions.py eda/
COPY models/iter4/audio_mel_decompositions.py models/iter4/
COPY models/iter5/physical_invariants.py models/iter5/
COPY models/iter7_full/model.py models/iter7_full/
COPY models/iter7_full/reports/iter7_full_best_weights.pt models/iter7_full/reports/
COPY service service
USER solar
EXPOSE 8000
CMD ["sh", "-c", "python -m alembic upgrade head && exec python -m uvicorn service.main:app --host 0.0.0.0 --port 8000"]
