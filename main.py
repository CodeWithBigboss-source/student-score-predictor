import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    "Hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "Scores": [20, 35, 50, 65, 70, 80, 90, 95]
}

df = pd.DataFrame(data)

X = df[["Hours"]]
y = df["Scores"]

model = LinearRegression()

model.fit(X, y)

prediction = model.predict([[6]])

print("Predicted Score:", prediction[0])