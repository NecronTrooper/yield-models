# Образ для воспроизводимого запуска тестов и экспериментов yield_models.
# Сборка:  docker build -t yield-models .
# Тесты:   docker run --rm yield-models
# Скрипт:  docker run --rm yield-models python src/run_experiments.py --help
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 нужен LightGBM и XGBoost (OpenMP)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# зависимости отдельным слоем: пересобираются только при изменении requirements.txt
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pytest.ini .
COPY src ./src
COPY tests ./tests
# данные в образ не входят: тесты, которым нужен датасет, пропускаются (skip);
# с данными: docker run --rm -v "$PWD/data:/app/data" yield-models

CMD ["python", "-m", "pytest"]
