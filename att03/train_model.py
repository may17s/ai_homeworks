#!/usr/bin/env python
# coding: utf-8

# Скрипт обучения моделей для веб-приложения прогнозирования списания инструмента.
# Извлекает ML-пайплайн из att02.ipynb и сохраняет обученные артефакты в папку models/.

# In[29]:


import os
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, roc_curve
)
from sklearn.feature_extraction.text import TfidfVectorizer
from collections import Counter
import joblib

warnings.filterwarnings('ignore')


# In[30]:


current_path = os.getcwd()
MODELS_DIR = os.path.join(current_path, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)


# In[31]:


# Загрузка данных
df = pd.read_parquet('data.parquet')
print(f"Размер датасета: {df.shape}")


# In[32]:


# Очистка и формирование данных
df['Date'] = pd.to_datetime(df['Date'])
df_sorted = df.sort_values(['Date', 'id']).reset_index(drop=True)

df_sorted['Next_Date'] = df_sorted.groupby('FullNameBuh')['Date'].shift(-1)
df_sorted['Days_In_Possession'] = (df_sorted['Next_Date'] - df_sorted['Date']).dt.days

today = pd.Timestamp.now()
df_sorted.loc[df_sorted['Days_In_Possession'].isna(), 'Days_In_Possession'] = (
    today - df_sorted['Date']
).dt.days

df_sorted = df_sorted[df_sorted['Qty'] > 0]
df_sorted = df_sorted[
    (df_sorted['Date'].dt.year >= 2000) & (df_sorted['Date'].dt.year <= 2026)
]

def get_category(name):
    if pd.isna(name):
        return 'Unknown'
    return str(name).split()[0]

df_sorted['Tool_Category'] = df_sorted['FullNameBuh'].apply(get_category)
df_sorted['Month'] = df_sorted['Date'].dt.to_period('M')
df_sorted['Year'] = df_sorted['Date'].dt.year

df_sorted['is_from_storeroom'] = (
    df_sorted['FromName'].str.contains('кладовая|склад', case=False, na=False)
).astype(int)

df_sorted['is_written_off'] = (
    df_sorted['ToName'] == 'Корзина списанных МБП ИК'
).astype(int)

df_sorted['Log_Price'] = np.log1p(df_sorted['Price'])
df_sorted['Log_Qty'] = np.log1p(df_sorted['Qty'])
df_sorted['Log_Days'] = np.log1p(df_sorted['Days_In_Possession'])


# In[33]:


# Формирование матрицы признаков
feature_cols = [
    'Price', 'Qty', 'Days_In_Possession', 'Year',
    'Log_Price', 'Log_Qty', 'Log_Days',
    'is_from_storeroom',
    'ToName', 'is_written_off', 'Tool_Category'
]

ml_df = df_sorted[feature_cols].dropna().reset_index(drop=True)
ml_to_df_idx = df_sorted.index[df_sorted[feature_cols].notna().all(axis=1)]

X_base = ml_df.drop(['is_written_off', 'Tool_Category'], axis=1)
y = ml_df['is_written_off']
ml_tool_category = ml_df['Tool_Category']

print(f"Размер матрицы признаков: {X_base.shape}")
print(f"Доля списаний: {y.mean():.1%}")


# In[34]:


# Разделение на выборки (60/20/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_base, y, test_size=0.4, random_state=42, stratify=y
)

X_eval, X_pred, y_eval, y_pred_target = train_test_split(
    X_test, y_test, test_size=0.5, random_state=42, stratify=y_test
)

print(f"Обучающая выборка 60%: {X_train.shape}")
print(f"Выборка для оценки 20%: {X_eval.shape}")
print(f"Выборка для прогноза 20%: {X_pred.shape}")


# In[35]:


# Добавление агрегированных статистик по категориям
def add_tcat_stats(X_data, tcat_series, stats_df):
    tcat_map = stats_df.set_index('Tool_Category').to_dict('index')
    cols = ['tCat_Avg_Price', 'tCat_Total_Qty', 'tCat_Unique_Users', 'tCat_WriteOff_Rate']
    defaults = {c: stats_df[c].mean() for c in cols}
    for col in cols:
        X_data[col] = tcat_series.map(lambda c: tcat_map.get(c, {}).get(col, defaults[col]))
    return X_data

train_tcat = ml_tool_category.loc[X_train.index]
eval_tcat = ml_tool_category.loc[X_eval.index]
pred_tcat = ml_tool_category.loc[X_pred.index]

train_tcat_stats = ml_tool_category.loc[X_train.index].to_frame('Tool_Category')
train_tcat_stats['ToName'] = df_sorted.loc[ml_to_df_idx[X_train.index], 'ToName'].values
train_tcat_stats[['Price', 'Qty', 'is_written_off']] = ml_df.loc[X_train.index, ['Price', 'Qty', 'is_written_off']].values

tcat_stats = train_tcat_stats.groupby('Tool_Category').agg(
    tCat_Avg_Price=('Price', 'mean'),
    tCat_Total_Qty=('Qty', 'sum'),
    tCat_Unique_Users=('ToName', 'nunique'),
    tCat_WriteOff_Rate=('is_written_off', 'mean')
).reset_index()

X_train = add_tcat_stats(X_train.copy(), train_tcat, tcat_stats)
X_eval = add_tcat_stats(X_eval.copy(), eval_tcat, tcat_stats)
X_pred = add_tcat_stats(X_pred.copy(), pred_tcat, tcat_stats)

print(f"Итоговая матрица признаков (train): {X_train.shape}")
print(f"Колонки: {X_train.columns.tolist()}")


# In[36]:


# Масштабирование
scaler = StandardScaler()
numeric_cols = X_train.select_dtypes(include=['number']).columns.tolist()

X_train_sscaled = scaler.fit_transform(X_train[numeric_cols])
X_eval_sscaled = scaler.transform(X_eval[numeric_cols])
X_pred_sscaled = scaler.transform(X_pred[numeric_cols])

print(f"Train: {X_train_sscaled.shape}, Eval: {X_eval_sscaled.shape}, Pred: {X_pred_sscaled.shape}")


# ### Обучение моделей

# In[37]:


# Модель 1: Логистическая регрессия
print("\n№1 Логистическая регрессия...")
lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
lr.fit(X_train_sscaled, y_train)
y_pred_lr = lr.predict(X_eval_sscaled)
y_proba_lr = lr.predict_proba(X_eval_sscaled)[:, 1]

# Модель 2: Метод случайного леса (Random Forest)
print("№2 Метод случайного леса...")
rf = RandomForestClassifier(
    n_estimators=100, max_depth=12,
    random_state=42, class_weight='balanced_subsample',
    n_jobs=-1
)
rf.fit(X_train[numeric_cols], y_train)
y_pred_rf = rf.predict(X_eval[numeric_cols])
y_proba_rf = rf.predict_proba(X_eval[numeric_cols])[:, 1]

# Модель 3: Градиентный бустинг
print("№3 Градиентный бустинг...")
gb = GradientBoostingClassifier(
    n_estimators=100, max_depth=5, learning_rate=0.1,
    random_state=42
)
gb.fit(X_train[numeric_cols], y_train)
y_pred_gb = gb.predict(X_eval[numeric_cols])
y_proba_gb = gb.predict_proba(X_eval[numeric_cols])[:, 1]

# Модель 4: MLP
print("№4 MLP (многослойный персептрон)...")
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32), activation='relu',
    max_iter=300, random_state=42, early_stopping=True,
    validation_fraction=0.1
)
mlp.fit(X_train_sscaled, y_train)
y_pred_mlp = mlp.predict(X_eval_sscaled)
y_proba_mlp = mlp.predict_proba(X_eval_sscaled)[:, 1]


# In[38]:


# Сравнение моделей
models_dict = {
    'Логистическая регрессия': (y_pred_lr, y_proba_lr),
    'Метод случайного леса': (y_pred_rf, y_proba_rf),
    'Градиентный бустинг': (y_pred_gb, y_proba_gb),
    'MLP (многослойный персептрон)': (y_pred_mlp, y_proba_mlp),
}

results = []
for name, (y_pred, y_proba) in models_dict.items():
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_eval, y_pred),
        'Precision': precision_score(y_eval, y_pred),
        'Recall': recall_score(y_eval, y_pred),
        'F1': f1_score(y_eval, y_pred),
        'ROC-AUC': roc_auc_score(y_eval, y_proba),
    })

results_df = pd.DataFrame(results).round(4)
print(results_df.to_string(index=False))


# In[39]:


# Выбор лучшей модели
best_idx = results_df['ROC-AUC'].idxmax()
best_model_name = results_df.loc[best_idx, 'Model']
print(f"\nЛучшая модель по ROC-AUC: {best_model_name} ({results_df.loc[best_idx, 'ROC-AUC']:.4f})")

model_map = {
    'Логистическая регрессия': lr,
    'Метод случайного леса': rf,
    'Градиентный бустинг': gb,
    'MLP (многослойный персептрон)': mlp,
}
best_model = model_map[best_model_name]


# In[40]:


# Прогноз на blind-выборке
if best_model_name in ['Логистическая регрессия', 'MLP (многослойный персептрон)']:
    blind_preds = best_model.predict(X_pred_sscaled)
    blind_proba = best_model.predict_proba(X_pred_sscaled)[:, 1]
else:
    blind_preds = best_model.predict(X_pred[numeric_cols])
    blind_proba = best_model.predict_proba(X_pred[numeric_cols])[:, 1]

print(f"Средняя предсказанная вероятность списания: {blind_proba.mean():.4f}")
print(f"Фактическая доля списаний: {y_pred_target.mean():.4f}")


# In[41]:


# Сохранение моделей и артефактов
joblib.dump(best_model, os.path.join(MODELS_DIR, 'best_model.pkl'))
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
joblib.dump(numeric_cols, os.path.join(MODELS_DIR, 'numeric_cols.pkl'))
joblib.dump(tcat_stats, os.path.join(MODELS_DIR, 'tcat_stats.pkl'))
joblib.dump(feature_cols, os.path.join(MODELS_DIR, 'feature_cols.pkl'))
joblib.dump(results_df, os.path.join(MODELS_DIR, 'model_results.pkl'))
joblib.dump(best_model_name, os.path.join(MODELS_DIR, 'best_model_name.pkl'))
joblib.dump(ml_tool_category.unique().tolist(), os.path.join(MODELS_DIR, 'tool_categories.pkl'))

print("Артефакты классификации списания сохранены.")


# In[42]:


# Сохраним данные для roc-кривой
roc_data = {}
for name, (_, proba) in models_dict.items():
    fpr, tpr, _ = roc_curve(y_eval, proba)
    roc_data[name] = (fpr, tpr)
joblib.dump(roc_data, os.path.join(MODELS_DIR, 'roc_data.pkl'))


# In[21]:


# Текстовая классификация (MLP + TF-IDF)
text_data = df_sorted['FullNameBuh'].fillna('').values
text_labels = df_sorted['Tool_Category'].values

label_encoder = LabelEncoder()
y_text = label_encoder.fit_transform(text_labels)
n_classes = len(label_encoder.classes_)
print(f"Количество категорий инструментов: {n_classes}")


# In[22]:


# TF-IDF векторизация
vectorizer = TfidfVectorizer(
    analyzer='char', ngram_range=(2, 4),
    max_features=5000, max_df=0.95, min_df=5
)
X_text = vectorizer.fit_transform(text_data)
print(f"Матрица TF-IDF: {X_text.shape}")


# In[23]:


# Фильтрация редких категорий
class_counts = Counter(y_text)
valid_classes = {cls for cls, cnt in class_counts.items() if cnt >= 2}
valid_mask = np.array([y in valid_classes for y in y_text])
X_text_filtered = X_text[valid_mask]
y_text_filtered = y_text[valid_mask]
print(f"После фильтрации: {X_text_filtered.shape[0]} образцов, {len(valid_classes)} категорий")


# In[24]:


# Разделение
X_t_train, X_t_test, y_t_train, y_t_test = train_test_split(
    X_text_filtered, y_text_filtered, test_size=0.2, random_state=42, stratify=y_text_filtered
)
print(f"Обучающая выборка: {X_t_train.shape}, Тестовая: {X_t_test.shape}")


# In[25]:


# MLP для текста
text_mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64), activation='relu',
    max_iter=300, random_state=42, early_stopping=True
)
text_mlp.fit(X_t_train, y_t_train)
y_t_pred = text_mlp.predict(X_t_test)

print(f"\nТочность (Accuracy): {accuracy_score(y_t_test, y_t_pred):.4f}")
print(f"F1 (взвешенный): {f1_score(y_t_test, y_t_pred, average='weighted'):.4f}")


# In[26]:


# Сохранение текстовых моделей
joblib.dump(text_mlp, os.path.join(MODELS_DIR, 'mlp_text.pkl'))
joblib.dump(vectorizer, os.path.join(MODELS_DIR, 'vectorizer.pkl'))
joblib.dump(label_encoder, os.path.join(MODELS_DIR, 'label_encoder.pkl'))


# In[27]:


# Важность признаков
print("Важность признаков")
feat_imp = pd.DataFrame({
    'feature': numeric_cols,
    'importance': rf.feature_importances_
}).sort_values('importance', ascending=False)

print("Топ-10 признаков, влияющих на списание:")
print(feat_imp.head(10).to_string(index=False))

joblib.dump(feat_imp, os.path.join(MODELS_DIR, 'feature_importance.pkl'))

print(f"\nВсе артефакты сохранены в: {MODELS_DIR}")
print("Файлы:")
for f in os.listdir(MODELS_DIR):
    print(f"  - {f}")

