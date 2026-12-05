# Исполняемая среда на базе официального легковесного образа Python 3.11 через зеркало Яндекса
FROM cr.yandex/mirror/python:3.11-slim

# Настройка зеркала PyPI для быстрой и стабильной установки пакетов в РФ
ENV PIP_INDEX_URL=https://yandex.ru
ENV PIP_TRUSTED_HOST=mirror.yandex.ru

# Подмена репозиториев Debian на зеркало Яндекса для устранения ошибки exit code: 100
RUN sed -i 's|deb.debian.org|mirror.yandex.ru|g' /etc/apt/sources.list.d/debian.sources && \
    sed -i 's|security.debian.org|mirror.yandex.ru|g' /etc/apt/sources.list.d/debian.sources && \
    apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    gfortran \
    libopenblas-dev \
    liblapack-dev \
    && rm -rf /var/lib/apt/lists/*

# Установка рабочей директории внутри контейнера
WORKDIR /workspace

# Копируем файл зависимостей и устанавливаем их (с кэшированием слоев Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Копируем всю папку с кодом приложения и весами моделей
COPY ./app ./app

# Открываем порт 8000, на котором работает наше FastAPI-приложение
EXPOSE 8000

# Команда для запуска веб-сервера uvicorn внутри контейнера
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
