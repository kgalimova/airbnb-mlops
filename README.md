# Airbnb MLOps

Проект по курсу ML/DLOps.

## Описание проекта

Цель проекта – разработка модели машинного обучения
для прогнозирования стоимости аренды жилья на Airbnb
и развёртывание модели в виде API с использованием Docker.

Задача машинного обучения  регрессия.
Целевая переменная – price.

## Данные

Источник данных: Inside Airbnb (London).

Загрузка данных осуществляется из S3 с помощью boto3.

Исходный датасет содержит 20 151 наблюдение.
После удаления дубликатов осталось 19 191 наблюдение.

Разделение данных осуществляется по дате сбора:

| Выборка | Дата | Количество наблюдений |
|---|---|---:|
| Train | 2026-03-21 | 5724 |
| Validation | 2026-06-19 | 6846 |
| Test | 2026-09-17 | 6621 |

## Предобработка данных и модель

Числовые признаки:

- latitude
- longitude
- accommodates
- bathrooms
- bedrooms
- beds
- minimum_nights

Категориальные признаки:

- neighbourhood_cleansed
- property_type
- room_type

Для предобработки данных используются:

- SimpleImputer – заполнение пропусков медианными значениями
- StandardScaler – стандартизация числовых признаков
- OneHotEncoder – кодирование категориальных признаков
- ColumnTransformer – объединение преобразований.

Модель машинного обучения – LinearRegression.

Предобработка и модель объединены в sklearn Pipeline.
Обучение выполняется только на обучающей выборке.

Обученный Pipeline сохраняется в файл model.pkl
с помощью pickle.

## Метрики модели

| Метрика | Validation | Test |
|---|---:|---:|
| MAE | 114.5525 | 112.0801 |
| RMSE | 416.3343 | 440.7805 |
| R2 | 0.1594 | 0.1149 |

## Инструменты

- Python 3.11
- pandas
- NumPy
- scikit-learn
- boto3
- Jupyter Notebook
- FastAPI
- Pydantic
- Uvicorn
- Docker
- Docker Compose
- Git и GitHub

## Структура проекта

- 01_training.ipynb – загрузка данных, предобработка,
  обучение и оценка модели.
- 02_pipeline.ipynb – создание, обучение, сохранение
  и проверка sklearn Pipeline.
- train.py – скрипт обучения и сохранения модели.
- api.py – API для получения предсказаний.
- Dockerfile.train – Docker-образ сервиса обучения.
- Dockerfile.api – Docker-образ сервиса API.
- compose.yaml – конфигурация Docker Compose.
- requirements.txt – зависимости проекта.

## Настройка окружения

Для запуска проекта необходимы Docker и Docker Compose.

В корневой директории проекта необходимо создать файл .env
с параметрами подключения к S3:

```env
AWS_ACCESS_KEY_ID=<your_access_key>
AWS_SECRET_ACCESS_KEY=<your_secret_key>
AWS_DEFAULT_REGION=<your_region>
S3_ENDPOINT_URL=<your_endpoint_url>
S3_BUCKET=<your_bucket>
S3_KEY=<your_object_key>
```

Файл .env не добавляется в Git и не копируется
в Docker-образы.

## Docker Batch

Для запуска обучения модели необходимо выполнить:

```bash
docker compose up --build train
```

Контейнер train автоматически:

1. Загружает данные из S3.
2. Удаляет дубликаты и разделяет данные на выборки.
3. Выполняет предобработку данных и обучение модели.
4. Рассчитывает метрики качества.
5. Сохраняет обученный Pipeline в /models/model.pkl.
6. Завершает работу с кодом 0.

Модель сохраняется в Docker Volume model_data.

## Docker API и Docker Compose

Для запуска всей системы необходимо выполнить:

```bash
docker compose up --build
```

Docker Compose запускает два сервиса:

- train – обучение и сохранение модели
- api – загрузка обученной модели и получение предсказаний

Сервис api запускается после успешного завершения train.

Оба сервиса используют общий Docker Volume model_data.

Модель загружается при запуске API.
Повторное обучение модели внутри API не выполняется.

Документация Swagger UI доступна по адресу:
http://localhost:8000/docs

## Пример HTTP-запроса

Метод: POST

Адрес: http://localhost:8000/predict

Тело запроса (JSON):

```json
{
  "latitude": 51.5074,
  "longitude": -0.1278,
  "accommodates": 2,
  "bathrooms": 1.0,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 2,
  "neighbourhood_cleansed": "Westminster",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```

Запрос можно отправить через Swagger UI,
выбрав POST /predict, Try it out и Execute.

Пример ответа:

```json
{
  "prediction": 286.9095522614407
}
```

Код ответа: 200 OK.

Для признаков bathrooms, bedrooms, beds и minimum_nights
допускается значение null.
Пропущенные значения обрабатываются внутри Pipeline.

## Остановка контейнеров

Для остановки работающих контейнеров необходимо
нажать Ctrl+C, затем выполнить:

```bash
docker compose down
```

Docker Volume с обученной моделью сохраняется.

## Этапы проекта

- [x] Создание репозитория
- [x] Загрузка данных и обучение модели
- [x] Создание sklearn Pipeline
- [x] Docker Batch
- [x] Docker API и Docker Compose