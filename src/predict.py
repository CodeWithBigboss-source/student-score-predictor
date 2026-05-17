import joblib

# Load model
model = joblib.load("models/student_score_model.pkl")

# Predict
prediction = model.predict([[6]])

print("Prediction for 6 hours:", prediction[0])