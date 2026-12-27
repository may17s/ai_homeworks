FROM python:3.11-slim

WORKDIR /app

# Установка системных зависимостей (минимальный набор)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Копируем файл установки необходимых пакетов python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код программы итоговой аттестации
COPY train_model.py .
COPY app.py .
COPY pages/ ./pages/
COPY data.parquet .

# Выполняем скрипт обучения моделей для веб-приложения (будет выполняться в докере)
RUN python train_model.py

# Порт веб-приложения
EXPOSE 8501

# Проверка жизнеспособности веб-приложения
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# Запуск Streamlit
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]