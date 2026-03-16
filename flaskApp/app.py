from flask import Flask, request, render_template
import pickle
import pandas as pd
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ML_MODELS_DIR = os.path.join(BASE_DIR, 'ml_models')
TECH_MODELS_DIR = os.path.join(BASE_DIR, 'tech_models')

print("Загрузка моделей...")

# Загружаем модели
with open(os.path.join(ML_MODELS_DIR, 'best_model1myp.pkl'), 'rb') as f:
    model_elastic = pickle.load(f)
print("✓ Модель для модуля упругости загружена")

with open(os.path.join(ML_MODELS_DIR, 'best_model2pr.pkl'), 'rb') as f:
    model_tensile = pickle.load(f)
print("✓ Модель для прочности загружена")

# Загружаем скейлеры
with open(os.path.join(TECH_MODELS_DIR, 'scalerSt.pkl'), 'rb') as f:
    scaler_elastic = pickle.load(f)
print("✓ Скейлер для модуля упругости загружен")

with open(os.path.join(TECH_MODELS_DIR, 'scaler2pr.pkl'), 'rb') as f:
    scaler_tensile = pickle.load(f)
print("✓ Скейлер для прочности загружен")

# ЕДИНЫЙ СПИСОК ВХОДНЫХ ПРИЗНАКОВ (11 штук)
INPUT_FEATURES = [
    'Соотношение матрица-наполнитель',
    'Плотность, кг/м3',
    'модуль упругости, ГПа',
    'Количество отвердителя, м.%',
    'Содержание эпоксидных групп,%_2',
    'Температура вспышки, С_2',
    'Поверхностная плотность, г/м2',
    'Потребление смолы, г/м2',
    'Угол нашивки',
    'Шаг нашивки',
    'Плотность нашивки'
]

print(f"✓ Используем {len(INPUT_FEATURES)} входных признаков")
print("✅ Все модели загружены успешно!\n")

@app.route('/')
def index():
    return render_template('index.html', features=INPUT_FEATURES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Собираем данные из формы
        input_data = {}
        for feature in INPUT_FEATURES:
            value = request.form.get(feature)
            if value and value.strip():
                try:
                    input_data[feature] = float(value)
                except ValueError:
                    return render_template('index.html', 
                                         features=INPUT_FEATURES,
                                         error=f"Поле '{feature}' должно содержать число")
            else:
                return render_template('index.html', 
                                     features=INPUT_FEATURES,
                                     error=f"Заполните поле: {feature}")
        
        # Создаем DataFrame с данными
        df = pd.DataFrame([input_data])
        
        # Прогноз для модуля упругости (используем ВСЕ признаки)
        X_scaled_elastic = scaler_elastic.transform(df[INPUT_FEATURES])
        pred_elastic = model_elastic.predict(X_scaled_elastic)[0]
        
        # Прогноз для прочности (используем ВСЕ признаки)
        X_scaled_tensile = scaler_tensile.transform(df[INPUT_FEATURES])
        pred_tensile = model_tensile.predict(X_scaled_tensile)[0]
        
        return render_template('index.html',
                             features=INPUT_FEATURES,
                             elastic=round(pred_elastic, 2),
                             tensile=round(pred_tensile, 2),
                             input_data=input_data)
    
    except Exception as e:
        print(f"Ошибка: {e}")
        return render_template('index.html',
                             features=INPUT_FEATURES,
                             error=f"Ошибка: {str(e)}")

if __name__ == '__main__':
    print("🚀 Запуск сервера...")
    print("📱 Откройте браузер: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)