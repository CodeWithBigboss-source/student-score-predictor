import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    "Hours": [1, 2, 3, 4, 5],
    "Scores": [20, 40, 50, 70, 90]
}

df = pd.DataFrame(data)

X = df[["Hours"]]
y = df["Scores"]

model = LinearRegression()

model.fit(X, y)

prediction = model.predict([[6]])

print("Predicted Score:", prediction[0])