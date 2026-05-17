import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/student_scores.csv")

plt.scatter(df["Hours"], df["Scores"])

plt.xlabel("Study Hours")
plt.ylabel("Scores")
plt.title("Hours vs Scores")

plt.show()