import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

data = {
    "Hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "Scores": [20, 35, 50, 65, 70, 80, 90, 95]
}

df = pd.DataFrame(data)

X = df[["Hours"]]
y = df["Scores"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

prediction = model.predict([[6]])

print("Prediction:", prediction[0])

y_pred = model.predict(X_test)

score = r2_score(y_test, y_pred)

print("R2 Score:", score)

plt.scatter(X, y)

plt.xlabel("Study Hours")
plt.ylabel("Scores")
plt.title("Hours vs Scores")

plt.show()