import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Прогнозирование", page_icon="🎯", layout="wide")

MODELS_DIR = "models"

st.title("🎯 Прогнозирование списания инструмента")
st.markdown(
    "Введите параметры инструмента — модель оценит вероятность его списания "
    "и выдаст практические рекомендации."
)

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    numeric_cols = joblib.load(os.path.join(MODELS_DIR, "numeric_cols.pkl"))
    tcat_stats = joblib.load(os.path.join(MODELS_DIR, "tcat_stats.pkl"))
    tool_categories = joblib.load(os.path.join(MODELS_DIR, "tool_categories.pkl"))
    best_name = joblib.load(os.path.join(MODELS_DIR, "best_model_name.pkl"))
    return model, scaler, numeric_cols, tcat_stats, tool_categories, best_name


try:
    model, scaler, numeric_cols, tcat_stats, tool_categories, best_name = load_artifacts()
except FileNotFoundError:
    st.error("Артефакты моделей не найдены. Запустите `python train_model.py`.")
    st.stop()

st.info(f"Используемая модель: **{best_name}**")

# Форма ввода
with st.form("predict_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Основные параметры**")
        price = st.number_input(
            "Цена, руб.", min_value=0.0, value=1000.0, step=100.0
        )
        qty = st.number_input("Количество", min_value=1, value=1, step=1)
        days = st.number_input(
            "Срок владения, дней", min_value=0, value=365, step=30
        )

    with col2:
        st.markdown("**Условия операции**")
        year = st.number_input("Год операции", min_value=2000, max_value=2026, value=2025, step=1)
        is_from_storeroom = st.selectbox(
            "Выдача со склада",
            options=[0, 1],
            format_func=lambda x: "Да" if x == 1 else "Нет",
        )

    with col3:
        st.markdown("**Категория инструмента**")
        if len(tool_categories) > 0:
            default_idx = 0
            category = st.selectbox("Категория", options=tool_categories, index=default_idx)
        else:
            category = st.text_input("Категория", value="Unknown")

    submitted = st.form_submit_button("🔮 Предсказать", type="primary", use_container_width=True)


# Предсказание
if submitted:
    # Подбор статистик по категории
    stats = tcat_stats[tcat_stats["Tool_Category"] == category]
    if len(stats) > 0:
        row = stats.iloc[0]
        tCat_Avg_Price = float(row["tCat_Avg_Price"])
        tCat_Total_Qty = float(row["tCat_Total_Qty"])
        tCat_Unique_Users = float(row["tCat_Unique_Users"])
        tCat_WriteOff_Rate = float(row["tCat_WriteOff_Rate"])
    else:
        tCat_Avg_Price = float(tcat_stats["tCat_Avg_Price"].mean())
        tCat_Total_Qty = float(tcat_stats["tCat_Total_Qty"].mean())
        tCat_Unique_Users = float(tcat_stats["tCat_Unique_Users"].mean())
        tCat_WriteOff_Rate = float(tcat_stats["tCat_WriteOff_Rate"].mean())

    input_dict = {
        "Price": float(price),
        "Qty": float(qty),
        "Days_In_Possession": float(days),
        "Year": float(year),
        "Log_Price": float(np.log1p(price)),
        "Log_Qty": float(np.log1p(qty)),
        "Log_Days": float(np.log1p(days)),
        "is_from_storeroom": float(is_from_storeroom),
        "tCat_Avg_Price": tCat_Avg_Price,
        "tCat_Total_Qty": tCat_Total_Qty,
        "tCat_Unique_Users": tCat_Unique_Users,
        "tCat_WriteOff_Rate": tCat_WriteOff_Rate,
    }

    input_df = pd.DataFrame([input_dict])[numeric_cols]

    # Предсказание (масштабирование для LR / MLP)
    try:
        if best_name in ["Логистическая регрессия", "MLP (многослойный персептрон)"]:
            X = scaler.transform(input_df)
            proba = float(model.predict_proba(X)[0, 1])
        else:
            proba = float(model.predict_proba(input_df)[0, 1])
    except Exception as e:
        st.error(f"Ошибка при предсказании: {e}")
        st.stop()

    st.divider()
    st.subheader("Результат")

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.metric("Вероятность списания", f"{proba:.1%}")
    with res_col2:
        verdict = "⚠️ Будет списан" if proba >= 0.5 else "✅ Останется в обороте"
        st.metric("Прогноз", verdict)

    st.progress(min(max(proba, 0.0), 1.0))

    # Рекомендации
    st.subheader("Рекомендации")
    if proba >= 0.7:
        st.error(
            "🔴 **Высокая вероятность списания.** Рекомендуется заранее заказать замену, "
            "подготовить акт списания и проверить наличие аналогов на складе."
        )
    elif proba >= 0.5:
        st.warning(
            "🟡 **Средняя вероятность списания.** Держите инструмент в резерве, "
            "контролируйте состояние и планируйте закупку."
        )
    elif proba >= 0.3:
        st.info(
            "🔵 **Умеренная вероятность списания.** Плановое наблюдение, "
            "стандартный режим эксплуатации."
        )
    else:
        st.success(
            "🟢 **Низкая вероятность списания.** Инструмент в обороте, "
            "дополнительных действий не требуется."
        )

    # Входные данные
    with st.expander("📋 Входные данные и статистики категории"):
        st.dataframe(input_df.T.rename(columns={0: "Значение"}), use_container_width=True)