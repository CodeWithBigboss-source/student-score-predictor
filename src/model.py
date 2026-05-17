import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load data
df = pd.read_csv("student-score-predictor/data/student_scores.csv")

X = df[["Hours"]]
y = df["Scores"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Pipeline (CREATE FIRST)
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

# Train
pipe.fit(X_train, y_train)

# Predict
y_pred = pipe.predict(X_test)

# Evaluate
score = r2_score(y_test, y_pred)
print("R2 Score:", score)

# Create folder for model
os.makedirs("models", exist_ok=True)

# Save model (ONLY ONCE, AFTER TRAINING)
joblib.dump(pipe, "models/student_score_model.pkl")

print("Model saved!")