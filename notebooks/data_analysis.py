import pandas as pd

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Basic Information
print("Dataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nFirst 5 Rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFraud Distribution:")
print(df["Class"].value_counts())