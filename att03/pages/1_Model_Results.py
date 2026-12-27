import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Результаты моделей", page_icon="📊", layout="wide")

MODELS_DIR = "models"

st.title("📊 Результаты моделей")
st.markdown("Сравнение метрик качества обученных моделей, ROC-кривые и важность признаков.")


@st.cache_resource
def load_artifacts():
    results = joblib.load(os.path.join(MODELS_DIR, "model_results.pkl"))
    roc_data = joblib.load(os.path.join(MODELS_DIR, "roc_data.pkl"))
    feat_imp = joblib.load(os.path.join(MODELS_DIR, "feature_importance.pkl"))
    best_name = joblib.load(os.path.join(MODELS_DIR, "best_model_name.pkl"))
    return results, roc_data, feat_imp, best_name


try:
    results, roc_data, feat_imp, best_name = load_artifacts()
except FileNotFoundError:
    st.error("Артефакты моделей не найдены. Запустите `python train_model.py`.")
    st.stop()

# Сравнительная таблица
st.subheader("Сравнительная таблица моделей")

display_df = results.copy()
if "Model" in display_df.columns:
    display_df = display_df.set_index("Model")

st.dataframe(display_df.style.format("{:.4f}"), use_container_width=True)

st.success(
    f"🏆 **Лучшая модель по ROC-AUC:** {best_name} "
    f"(ROC-AUC = {display_df['ROC-AUC'].max():.4f})"
)

st.divider()

# ROC-кривые
st.subheader("ROC-кривые")

fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr) in roc_data.items():
    ax.plot(fpr, tpr, label=name, linewidth=2)
ax.plot([0, 1], [0, 1], "k--", label="Случайный классификатор", linewidth=1)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC-кривые моделей машинного обучения")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.3)
st.pyplot(fig)

st.divider()

# Важность признаков
st.subheader("Важность признаков (Метод случайного леса)")

fig2, ax2 = plt.subplots(figsize=(10, 6))
top = feat_imp.sort_values("importance", ascending=True)
colors = plt.cm.viridis(top["importance"] / top["importance"].max())
ax2.barh(top["feature"], top["importance"], color=colors)
ax2.set_xlabel("Важность")
ax2.set_title("Важность признаков")
ax2.grid(True, axis="x", alpha=0.3)
st.pyplot(fig2)

with st.expander("📋 Полная таблица важности признаков"):
    st.dataframe(feat_imp.sort_values("importance", ascending=False), use_container_width=True)

st.divider()
st.caption("Оценка проводилась на отложенной выборке 20% данных.")