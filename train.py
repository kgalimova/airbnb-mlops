import os
import io
import pickle

import boto3
import numpy as np
import pandas as pd

from dotenv import load_dotenv

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)

# Загрузка переменных окружения
load_dotenv()

# Параметры подключения к S3
S3_BUCKET = os.getenv("S3_BUCKET")
S3_KEY = os.getenv("S3_KEY")

# Создание клиента S3
s3 = boto3.client(
    "s3",
    endpoint_url=os.getenv("S3_ENDPOINT_URL"),
    region_name=os.getenv("AWS_DEFAULT_REGION")
)


# Функция загрузки данных из S3
def read_s3_csv(bucket, key):

    response = s3.get_object(
        Bucket=bucket,
        Key=key
    )

    with response["Body"] as body:
        df = pd.read_csv(body, dtype={"listing_id": str})

    return df


# Основная функция
def main():

    df = read_s3_csv(S3_BUCKET, S3_KEY)

    print("Данные успешно загружены из S3")
    print("Размер датасета:", df.shape)

    # Удаление дубликатов
    df_clean = df.drop_duplicates().copy()

    print("Размер датасета после удаления дубликатов:", df_clean.shape)

    # Хронологическое разделение данных
    train = df_clean[df_clean["snapshot_date"] == "2026-03-21"].copy()
    val = df_clean[df_clean["snapshot_date"] == "2026-06-19"].copy()
    test = df_clean[df_clean["snapshot_date"] == "2026-09-17"].copy()

    print("Train:", train.shape)
    print("Validation:", val.shape)
    print("Test:", test.shape)

        # Числовые признаки
    numeric_features = [
        "latitude",
        "longitude",
        "accommodates",
        "bathrooms",
        "bedrooms",
        "beds",
        "minimum_nights"
    ]

    # Категориальные признаки
    categorical_features = [
        "neighbourhood_cleansed",
        "property_type",
        "room_type"
    ]

    features = numeric_features + categorical_features
    target = "price"

    # Формирование выборок
    X_train = train[features]
    y_train = train[target]

    X_val = val[features]
    y_val = val[target]

    X_test = test[features]
    y_test = test[target]

    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)


    # Предобработка числовых признаков
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])

    # Предобработка категориальных признаков
    categorical_pipeline = Pipeline([
        ("encode", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # Объединение предобработки признаков
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric_features),
        ("category", categorical_pipeline, categorical_features)
    ])

    # Создание Pipeline
    pipeline = Pipeline([
        ("prepare", preprocessor),
        ("model", LinearRegression())
    ])


    # Обучение модели
    pipeline.fit(X_train, y_train)

    print("Модель успешно обучена")

    # Предсказания на валидационной выборке
    y_val_pred = pipeline.predict(X_val)

    print("\nМетрики на валидационной выборке:")
    print("MAE:", round(mean_absolute_error(y_val, y_val_pred), 4))
    print("RMSE:", round(root_mean_squared_error(y_val, y_val_pred), 4))
    print("R2:", round(r2_score(y_val, y_val_pred), 4))

    # Предсказания на тестовой выборке
    y_test_pred = pipeline.predict(X_test)

    print("\nМетрики на тестовой выборке:")
    print("MAE:", round(mean_absolute_error(y_test, y_test_pred), 4))
    print("RMSE:", round(root_mean_squared_error(y_test, y_test_pred), 4))
    print("R2:", round(r2_score(y_test, y_test_pred), 4))


    # Директория для сохранения модели
    model_dir = os.getenv("MODEL_DIR", "models")

    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "model.pkl")

    # Сохранение обученного Pipeline
    with open(model_path, "wb") as file:
        pickle.dump(pipeline, file)

    print("\nМодель успешно сохранена:", model_path)


if __name__ == "__main__":
    main()

