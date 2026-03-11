from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("coffee_model.pkl")

@app.get("/predict")
def predict(
    temperature: float,
    weekend: int,
    rain: int,
    promotion: int
):
    features = [[temperature, weekend, rain, promotion]]
    prediction = model.predict(features)

    return {"coffee_sales": float(prediction[0])}