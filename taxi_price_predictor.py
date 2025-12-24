import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# === ЗАГРУЗКА МОДЕЛИ ===
@st.cache_resource
def load_model():
    with open('taxi_model.pkl', 'rb') as f:
        models = pickle.load(f)
    with open('taxi_features.pkl', 'rb') as f:
        features = pickle.load(f)
    with open('taxi_encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    return models, features, encoders

def preprocess(df, features, encoders):
    df = df[features].copy()
    for col in features:
        if col in encoders:
            df[col] = df[col].fillna('missing').astype(str)
            le = encoders[col]
            df[col] = df[col].apply(lambda x: x if x in le.classes_ else 'missing')
            if 'missing' not in le.classes_:
                le.classes_ = np.append(le.classes_, 'missing')
            df[col] = le.transform(df[col])
        else:
            df[col] = df[col].fillna(0)
    return df

# === СТИЛИ ===
st.set_page_config(
    page_title="🚕 Прогноз цены такси",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #2e86ab;
        border-bottom: 2px solid #2e86ab;
        padding-bottom: 0.5rem;
        margin-top: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .prediction-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2e86ab;
        margin: 1rem 0;
    }
    .stButton>button {
        background-color: #2e86ab;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# === ЗАГОЛОВОК ===
st.markdown('<div class="main-header">📊 Аналитическая система прогноза стоимости такси</div>', unsafe_allow_html=True)
st.write("""
Система машинного обучения для прогнозирования стоимости поездки с оценкой неопределённости.  
Загрузите CSV с поездками или введите параметры вручную.
""")

models, features, encoders = load_model()

# === РЕЖИМЫ ===
analysis_mode = st.radio(
    "Выберите режим анализа:",
    ["📁 Анализ файла с данными", "🔍 Индивидуальный расчет"],
    horizontal=True
)

if analysis_mode == "📁 Анализ файла с данными":
    st.markdown('<div class="section-header">Массовый анализ данных</div>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Перетащите CSV файл для анализа", type="csv")
    
    if uploaded_file:
        try:
            data = pd.read_csv(uploaded_file)
            st.success(f"Файл обработан: {len(data)} записей обнаружено")
            
            if all(col in data.columns for col in features):
                processed_data = preprocess(data, features, encoders)
                low_raw = models[0.1].predict(processed_data)
                med_raw = models[0.5].predict(processed_data)
                high_raw = models[0.9].predict(processed_data)
                
                # Защита от отрицательных цен
                low = np.maximum(0.0, low_raw)
                med = np.maximum(low, med_raw)
                high = np.maximum(med, high_raw)
                
                data['Прогноз'] = np.round(med, 2)
                data['Нижняя_граница'] = np.round(low, 2)
                data['Верхняя_граница'] = np.round(high, 2)
                data['Ширина_интервала'] = np.round(high - low, 2)
                
                # === Метрики ===
                avg_pred = np.mean(med)
                min_pred = np.min(med)
                max_pred = np.max(med)
                avg_interval = np.mean(data['Ширина_интервала'])
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Записей", len(data))
                    st.markdown('</div>', unsafe_allow_html=True)
                with col2:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Средняя цена", f"{avg_pred:.2f} руб.")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col3:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Диапазон", f"{min_pred:.0f}–{max_pred:.0f} руб.")
                    st.markdown('</div>', unsafe_allow_html=True)
                with col4:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.metric("Средний интервал", f"±{avg_interval/2:.2f} руб.")
                    st.markdown('</div>', unsafe_allow_html=True)
                
                # === ВИЗУАЛИЗАЦИЯ ===
                st.markdown('<div class="section-header">Распределение прогнозов и неопределённость</div>', unsafe_allow_html=True)
                
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))
                plt.style.use('default')
                
                # 1. Распределение прогнозируемых цен
                axes[0, 0].hist(med, bins=30, color='#1f77b4', alpha=0.8, edgecolor='black')
                axes[0, 0].axvline(avg_pred, color='red', linestyle='--', label=f'Среднее: {avg_pred:.2f}')
                axes[0, 0].set_title('Распределение прогнозируемых цен')
                axes[0, 0].set_xlabel('Цена (руб.)')
                axes[0, 0].set_ylabel('Частота')
                axes[0, 0].legend()
                axes[0, 0].grid(True, linestyle='--', alpha=0.6)
                
                # 2. Зависимость ширины интервала от прогноза
                scatter = axes[0, 1].scatter(med, data['Ширина_интервала'], alpha=0.6, c=med, cmap='viridis')
                axes[0, 1].set_xlabel('Прогноз (руб.)')
                axes[0, 1].set_ylabel('Ширина интервала (руб.)')
                axes[0, 1].set_title('Неопределённость vs. Прогноз')
                plt.colorbar(scatter, ax=axes[0, 1], label='Прогноз')
                axes[0, 1].grid(True, linestyle='--', alpha=0.6)
                
                # 3. Топ-5 самых неопределённых записей
                top_uncertain = data.nlargest(5, 'Ширина_интервала')
                axes[1, 0].barh(range(5), top_uncertain['Ширина_интервала'], color='#ff7f0e')
                axes[1, 0].set_yticks(range(5))
                axes[1, 0].set_yticklabels([f"Запись #{i+1}" for i in range(5)])
                axes[1, 0].set_xlabel('Ширина интервала (руб.)')
                axes[1, 0].set_title('Топ-5 самых неопределённых прогнозов')
                axes[1, 0].grid(True, axis='x', linestyle='--', alpha=0.6)
                
                # 4. Распределение интервалов по категориям (если есть категориальные признаки)
                categorical_cols = [col for col in features if col in encoders]
                if categorical_cols:
                    cat_col = categorical_cols[0]  # Возьмём первый категориальный признак
                    if cat_col in data.columns:
                        # Раскодируем категории
                        le = encoders[cat_col]
                        data[cat_col] = data[cat_col].astype(str)
                        data['cat_decoded'] = data[cat_col].apply(
                            lambda x: le.inverse_transform([le.transform([x])[0]])[0] if x in le.classes_ else x
                        )
                        # Средняя ширина по категории
                        cat_interval = data.groupby('cat_decoded')['Ширина_интервала'].mean().sort_values(ascending=False)
                        cat_interval.plot(kind='bar', ax=axes[1, 1], color='#2ca02c')
                        axes[1, 1].set_title(f'Средняя неопределённость по\n"{cat_col}"')
                        axes[1, 1].set_ylabel('Средняя ширина (руб.)')
                        axes[1, 1].tick_params(axis='x', rotation=45)
                else:
                    axes[1, 1].text(0.5, 0.5, 'Нет категориальных\nпризнаков', ha='center', va='center', fontsize=12)
                    axes[1, 1].set_title('Анализ по категориям')
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # === Таблица самых неопределённых записей ===
                st.markdown('<div class="section-header">Топ-5 самых неопределённых прогнозов</div>', unsafe_allow_html=True)
                st.dataframe(
                    top_uncertain[[*features, 'Прогноз', 'Нижняя_граница', 'Верхняя_граница', 'Ширина_интервала']],
                    use_container_width=True
                )
                
                # === Экспорт ===
                csv_data = data.to_csv(index=False, encoding='utf-8-sig')
                st.download_button(
                    label="📥 Выгрузить результаты анализа",
                    data=csv_data,
                    file_name=f"анализ_такси_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                    mime="text/csv"
                )
                
            else:
                missing = [col for col in features if col not in data.columns]
                st.error(f"Отсутствуют необходимые столбцы: {missing}")
                
        except Exception as e:
            st.error(f"Ошибка обработки: {str(e)}")

else:
    st.markdown('<div class="section-header">Индивидуальный расчет стоимости</div>', unsafe_allow_html=True)
    
    st.write("Введите параметры поездки для получения прогноза:")
    
    input_values = {}
    cols = st.columns(2)
    
    for i, feature in enumerate(features):
        with cols[i % 2]:
            if feature in encoders:
                options = list(encoders[feature].classes_)
                if 'missing' in options:
                    options.remove('missing')
                selected_option = st.selectbox(f"Параметр: {feature}", options)
                input_values[feature] = encoders[feature].transform([selected_option])[0]
            else:
                input_values[feature] = st.number_input(
                    f"Параметр: {feature}",
                    value=0.0,
                    key=feature
                )
    
    if st.button("🔄 Рассчитать стоимость", type="primary"):
        input_df = pd.DataFrame([input_values])
        processed = preprocess(input_df, features, encoders)
        
        low_raw = models[0.1].predict(processed)[0]
        med_raw = models[0.5].predict(processed)[0]
        high_raw = models[0.9].predict(processed)[0]
        
        low = max(0.0, low_raw)
        med = max(low, med_raw)
        high = max(med, high_raw)
        
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.subheader("Результат прогноза")
        
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Прогнозируемая цена", f"{med:.2f} руб.")
        with col_b:
            st.metric("90% интервал", f"{low:.2f} – {high:.2f} руб.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.errorbar(med, 0, xerr=[[med - low], [high - med]], fmt='o', capsize=10, capthick=2, color='#1f77b4', markersize=12)
        ax.set_xlim(0, max(high + 10, 50))
        ax.set_yticks([])
        ax.set_xlabel('Цена (руб.)')
        ax.set_title('Прогноз с 90% доверительным интервалом')
        ax.grid(True, axis='x', linestyle='--', alpha=0.7)
        st.pyplot(fig)

st.markdown("---")
st.markdown("""
### 📊 О системе прогноза стоимости такси

**Цель**: Прогнозировать стоимость поездки на такси с оценкой неопределённости.  
**Метод**: Квантильная регрессия на основе XGBoost (квантили 10%, 50%, 90%).  
**Особенности**:
- Автоматическая обработка категориальных признаков (погода, время суток и др.)
- Гарантированная неотрицательность прогноза
- Анализ неопределённости: где модель "не уверена"
- Готовность к массовой обработке CSV-файлов
""")

st.caption("© 2025 Аналитическая система прогноза такси | Все права защищены")