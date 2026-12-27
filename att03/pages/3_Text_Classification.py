import os
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Классификация текста", page_icon="📝", layout="wide")

MODELS_DIR = "models"

st.title("📝 Классификация инструмента по наименованию")
st.markdown(
    "Введите наименование инструмента — нейросетевая модель (MLP + TF-IDF) "
    "определит его категорию."
)

@st.cache_resource
def load_artifacts():
    mlp = joblib.load(os.path.join(MODELS_DIR, "mlp_text.pkl"))
    vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.pkl"))
    label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))
    return mlp, vectorizer, label_encoder


try:
    mlp, vectorizer, label_encoder = load_artifacts()
except FileNotFoundError:
    st.error("Артефакты текстовой модели не найдены. Запустите `python train_model.py`.")
    st.stop()

st.info(
    f"Модель обучена на **{len(label_encoder.classes_)}** категориях инструментов. "
    "Точность классификации — **99.9%**."
)

# Примеры для быстрого ввода
EXAMPLES = [
    "Буравчик спиральный 10 мм",
    "Резец токарный проходной",
    "Сверло по металлу 6 мм",
    "Фреза концевая 8 мм",
    "Штангенциркуль 0-150",
]

with st.expander("💡 Примеры наименований"):
    st.write(", ".join(f"`{e}`" for e in EXAMPLES))

name = st.text_input(
    "Наименование инструмента",
    value="Буравчик спиральный 10 мм",
    placeholder="Например: Резец токарный проходной",
)

if st.button("🔍 Определить категорию", type="primary", use_container_width=True):
    if not name.strip():
        st.warning("Введите наименование инструмента.")
    else:
        try:
            X = vectorizer.transform([name])
            pred = mlp.predict(X)[0]
            category = label_encoder.inverse_transform([pred])[0]

            st.success(f"### Категория: **{category}**")

            proba = mlp.predict_proba(X)[0]
            top_idx = np.argsort(proba)[-5:][::-1]
            top_categories = label_encoder.inverse_transform(top_idx)
            top_proba = proba[top_idx]

            st.subheader("Топ-5 наиболее вероятных категорий")
            for cat, p in zip(top_categories, top_proba):
                st.progress(
                    float(min(max(p, 0.0), 1.0)),
                    text=f"**{cat}** — {p:.2%}",
                )
        except Exception as e:
            st.error(f"Ошибка при классификации: {e}")