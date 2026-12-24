FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fraudlens fraudlens
COPY policies policies
COPY web web
RUN useradd --create-home --uid 10001 fraudlens && chown -R fraudlens:fraudlens /app
USER fraudlens
RUN python -m fraudlens prepare --n 12000 --seed 42 && python -m fraudlens evaluate --n 80 --seed 42
EXPOSE 8000
CMD ["python","-m","uvicorn","fraudlens.api:app","--host","0.0.0.0","--port","8000"]
