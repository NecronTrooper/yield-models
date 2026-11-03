# yield_models

Код экспериментов по прогнозированию урожайности зерновых по районам Казахстана: 7 моделей и ансамбль, вложенная кросс-валидация, схемы проверки по случайным фолдам и по годам. Данные в репозиторий не входят.

## Структура

```
src/            код: данные, модели, проверка, метрики, запуск экспериментов
tests/          unit-тесты (pytest)
Dockerfile      образ для воспроизводимого запуска тестов и экспериментов
Jenkinsfile     CI-пайплайн: сборка образа и тесты на каждый коммит
jenkins/        Dockerfile и docker-compose для локального Jenkins
```

## Тесты

Локально:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
.venv/bin/python -m pytest
```

В Docker:

```bash
docker build -t yield-models .
docker run --rm yield-models
```

Тесты, которым нужен датасет (`data/master_dataset_districts.csv`), без него пропускаются; остальные работают на синтетических данных. Чтобы запустить все, смонтируйте каталог с данными:

```bash
docker run --rm -v "$PWD/data:/app/data" yield-models
```

## CI (Jenkins)

```bash
docker compose -f jenkins/docker-compose.yml up -d --build   # http://localhost:8080
```

Пайплайн из `Jenkinsfile` проверяет репозиторий каждые 2 минуты, на новый коммит собирает образ и запускает в нём тесты. Параметр `PUSH_IMAGE` отправляет образ в Docker Hub (нужны credentials `dockerhub`).
