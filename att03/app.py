import os
import joblib
import streamlit as st

st.set_page_config(
    page_title="Прогнозирование списания инструмента",
    page_icon="🔧",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }

    .hero {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2.5rem 2.5rem;
        border-radius: 18px;
        color: #fff;
        margin-bottom: 2rem;
        box-shadow: 0 12px 32px rgba(102, 126, 234, 0.30);
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute;
        top: -60%;
        right: -10%;
        width: 420px;
        height: 420px;
        background: rgba(255, 255, 255, 0.10);
        border-radius: 50%;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.5px;
    }
    .hero p {
        margin: 0.6rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.95;
    }

    .kpi-card {
        background: #fff;
        border: 1px solid #e6e9ef;
        border-radius: 14px;
        padding: 1.3rem 1rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        text-align: center;
        transition: transform 0.2s ease;
    }
    .kpi-card:hover { transform: translateY(-3px); }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #718096;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-top: 0.4rem;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 700;
        color: #2d3748;
        margin: 1.8rem 0 1rem 0;
        padding-left: 0.7rem;
        border-left: 4px solid #764ba2;
    }

    .tech-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        margin: 0.2rem;
        background: #f0f2f8;
        color: #4a5568;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
        border: 1px solid #d9dce5;
    }

    /* Карточки навигации */
    .nav-card {
        background: #fff;
        border: 1px solid #e6e9ef;
        border-radius: 14px;
        padding: 1.4rem;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        height: 100%;
        transition: box-shadow 0.2s ease;
    }
    .nav-card:hover {
        box-shadow: 0 8px 20px rgba(102, 126, 234, 0.18);
        border-color: #667eea;
    }
    .nav-card .icon { font-size: 2rem; }
    .nav-card h3 {
        margin: 0.6rem 0 0.5rem 0;
        color: #2d3748;
        font-size: 1.15rem;
    }
    .nav-card p {
        color: #718096;
        font-size: 0.9rem;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🔧 Прогнозирование списания инструмента</h1>
    <p>Веб-приложение на основе машинного обучения для машиностроительной промышленности</p>
</div>
""", unsafe_allow_html=True)

# Загрузка артефактов
MODELS_DIR = "models"
has_models = os.path.exists(os.path.join(MODELS_DIR, "best_model.pkl"))

best_model_name = "—"
best_auc = "—"

if has_models:
    try:
        results = joblib.load(os.path.join(MODELS_DIR, "model_results.pkl"))
        best_model_name = joblib.load(os.path.join(MODELS_DIR, "best_model_name.pkl"))
        if hasattr(results, "columns") and "ROC-AUC" in results.columns:
            best_auc = f"{results['ROC-AUC'].max():.4f}"
    except Exception:
        pass

k1, k2, k3, k4 = st.columns(4)

kpi_data = [
    ("148 497", "Записей в датасете"),
    ("889",     "Категорий инструмента"),
    (best_auc,  "ROC-AUC лучшей модели"),
    ("4",       "Обученных модели"),
]

for col, (value, label) in zip((k1, k2, k3, k4), kpi_data):
    with col:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value">{value}</div>
            <div class="kpi-label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

# Навигация
st.markdown('<div class="section-title">📌 Разделы приложения</div>', unsafe_allow_html=True)

nav1, nav2, nav3 = st.columns(3)

with nav1:
    with st.container(border=True):
        st.markdown("### 📊 Результаты моделей")
        st.caption("Сравнение метрик качества, ROC-кривые, важность признаков.")
        st.page_link("pages/1_Model_Results.py", label="Открыть →", icon="📊")

with nav2:
    with st.container(border=True):
        st.markdown("### 🎯 Прогнозирование")
        st.caption("Ввод параметров инструмента и вероятность его списания с рекомендациями.")
        st.page_link("pages/2_Predict.py", label="Открыть →", icon="🎯")

with nav3:
    with st.container(border=True):
        st.markdown("### 📝 Классификация текста")
        st.caption("Определение категории инструмента по его наименованию (MLP + TF-IDF).")
        st.page_link("pages/3_Text_Classification.py", label="Открыть →", icon="📝")

# О проекте
st.markdown('<div class="section-title">ℹ️ О проекте</div>', unsafe_allow_html=True)

st.markdown("""
Приложение прогнозирует вероятность списания инструмента на основе исторических данных
о его движении в производственной базе данных. Используется модель **бинарной классификации**
(целевая переменная `is_written_off`).

**Задачи, решаемые приложением:**
- 🎯 Прогнозирование вероятности списания конкретного инструмента
- 📊 Сравнение моделей машинного обучения по метрикам качества
- 🔍 Анализ факторов, влияющих на списание
- 📝 Автоматическая категоризация инструмента по наименованию
""")

# Технологии
st.markdown('<div class="section-title">🛠 Технологии</div>', unsafe_allow_html=True)

techs = [
    "Python 3.11", "Pandas", "NumPy", "Scikit-learn",
    "Streamlit", "Matplotlib", "Seaborn", "Joblib", "Docker",
]
st.markdown(" ".join(f'<span class="tech-badge">{t}</span>' for t in techs), unsafe_allow_html=True)

# Статус моделей
st.divider()

if has_models:
    st.success(f"✅ Модели загружены. Лучшая модель: **{best_model_name}** (ROC-AUC = {best_auc})")
else:
    st.warning(
        "⚠️ Модели не найдены. Запустите `python train_model.py` для обучения моделей "
        "или `docker compose up --build`."
    )

st.caption("Итоговый проект · Защита проектной работы")