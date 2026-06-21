import pandas as pd
import joblib

from lime.lime_tabular import LimeTabularExplainer
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load model
model = joblib.load("models/fraud_model.pkl")

# Create LIME explainer
explainer = LimeTabularExplainer(
    X_train.values,
    feature_names=X.columns,
    class_names=["Normal", "Fraud"],
    mode="classification"
)

# Explain first transaction
exp = explainer.explain_instance(
    X_test.iloc[0].values,
    model.predict_proba,
    num_features=10
)

# Save explanation
exp.save_to_file("reports/lime_report.html")

print("LIME report saved successfully!")