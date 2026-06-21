import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/creditcard.csv")

# Fraud distribution
df["Class"].value_counts().plot(kind="bar")

plt.title("Fraud vs Normal Transactions")
plt.xlabel("Class")
plt.ylabel("Count")

plt.show()