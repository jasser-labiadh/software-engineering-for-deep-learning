FROM python:3.12-slim

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY src/ src/
COPY results/ results/
COPY processed/ processed/

EXPOSE 8501

CMD ["gunicorn", "-b", "0.0.0.0:8501", "-w", "1", "-t", "120", "app.app:server"]
