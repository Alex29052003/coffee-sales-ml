import pandas as pd
from sklearn.linear_model import LinearRegression
import glob
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

files = glob.glob("data_v2/*.csv")
all_data = []
for file in files:
    df = pd.read_csv(file)
    all_data.append(df)
data = pd.concat(all_data, ignore_index=True) 

print(data)
X = data[["temperature", "weekend", "rain", "promotion"]]
y = data["coffee_sales"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("MAE:", mae)
print("MSE:", mse)
print("R2:", r2)

print("Коэффициент:", model.coef_)
print("Свободный член:", model.intercept_)
plt.scatter(data["temperature"], data["coffee_sales"])
plt.plot(data["temperature"], model.predict(X))

plt.xlabel("temperature")
plt.ylabel("coffee_sales")
plt.title("Coffee sales vs temperature")

joblib.dump(model, "coffee_model.pkl")

print("Модель успешно обучена и сохранена.")
plt.show()