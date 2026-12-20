import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score
)


st.set_page_config(
    page_title="Airbnb Price Monitoring",
    layout="wide"
)

st.title("Мониторинг предсказаний цен Airbnb")

st.write(
    "Сравнение предсказаний модели на базовой "
    "и новой выборках."
)


baseline = pd.read_csv("predictions/baseline.csv")
new = pd.read_csv("predictions/new.csv")


st.header("Описание выборок")

st.write("Базовая выборка: июнь 2026 года")
st.write("Новая выборка: сентябрь 2026 года")

col1, col2 = st.columns(2)

with col1:
    st.metric("Базовая выборка", len(baseline))

with col2:
    st.metric("Новая выборка", len(new))


# Сравнение распределений предсказаний
st.header("Распределение предсказанных цен")

fig, ax = plt.subplots(figsize=(10, 5))

bins = np.histogram_bin_edges(
    pd.concat([baseline["predicted_price"], new["predicted_price"]]),
    bins=50
)

ax.hist(
    baseline["predicted_price"],
    bins=bins,
    alpha=0.5,
    density=True,
    label="Базовая выборка"
)

ax.hist(
    new["predicted_price"],
    bins=bins,
    alpha=0.5,
    density=True,
    label="Новая выборка"
)

ax.set_xlabel("Предсказанная цена")
ax.set_ylabel("Плотность")
ax.legend()

st.pyplot(fig)
plt.close(fig)


st.subheader("Сравнение разброса предсказанных цен")

fig, ax = plt.subplots(figsize=(10, 5))

ax.boxplot(
    [baseline["predicted_price"], new["predicted_price"]],
    tick_labels=["Базовая выборка", "Новая выборка"]
)

ax.set_ylabel("Предсказанная цена")

st.pyplot(fig)
plt.close(fig)


st.header("Сравнение статистик предсказаний")

statistics = pd.DataFrame({
    "Базовая выборка": baseline["predicted_price"].describe(),
    "Новая выборка": new["predicted_price"].describe()
})

statistics.index = [
    "Количество наблюдений",
    "Среднее",
    "Стандартное отклонение",
    "Минимум",
    "25-й процентиль",
    "Медиана",
    "75-й процентиль",
    "Максимум"
]
st.dataframe(statistics.round(2))


# Сравнение качества модели
st.header("Сравнение качества модели")

def calculate_metrics(data):

    y_true = data["actual_price"]
    y_pred = data["predicted_price"]

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }

metrics = pd.DataFrame({
    "Базовая выборка": calculate_metrics(baseline),
    "Новая выборка": calculate_metrics(new)
})

metrics["Изменение"] = (
    metrics["Новая выборка"] - metrics["Базовая выборка"]
)

st.dataframe(metrics.round(4))

st.header("Результаты мониторинга")
st.write(
    "Распределения предсказанных цен на базовой и новой "
    "выборках практически совпадают. Выраженного дрейфа "
    "предсказаний визуально не наблюдается."
)

st.write(
    "На новой выборке значение MAE немного снизилось, "
    "однако RMSE увеличилось, а R2 уменьшилось. "
    "Это свидетельствует об ухудшении качества модели "
    "по отдельным метрикам."
)

st.write(
    "Необходимо продолжать мониторинг качества модели "
    "при поступлении новых данных."
)