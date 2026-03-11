# Coffee Sales Prediction

Небольшой ML-проект для прогнозирования продаж кофе на основе погодных и бизнес факторов.

Используемые признаки
temperature - температура  
weekend - выходной день  
rain - дождь  
promotion - акция  

Используемые технологии
Python  
pandas  
scikit-learn  
FastAPI  
matplotlib  

Что делает проект
1. Загружает данные из CSV файлов
2. Обучает модель линейной регрессии
3. Делит данные на train и test
4. Считает метрики качества модели (MAE, MSE, R2)
5. Сохраняет обученную модель в файл coffee_model.pkl
6. Создает API для получения прогнозов

Пример запроса

/predict?temperature=15&weekend=1&rain=0&promotion=1

Пример ответа

{
  "coffee_sales": 281.7
}

Как запустить проект

1. Обучить модель

python train_model.py

2. Запустить API

uvicorn api:app --reload

3. Открыть в браузере

http://127.0.0.1:8000/docs