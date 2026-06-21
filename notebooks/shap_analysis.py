import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

print("Loading Dataset...")

# Load Dataset
df = pd.read_csv("data/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Loading Model...")

# Load Saved Model
model = joblib.load("models/fraud_model.pkl")

print("Generating SHAP Values...")

# SHAP Explainer
explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_test)

# SHAP Summary Plot
shap.summary_plot(
    shap_values,
    X_test,
    show=False
)

plt.tight_layout()

# Save Image
plt.savefig(
    "reports/shap_summary.png",
    bbox_inches="tight"
)

plt.close()

print("SHAP Summary Saved Successfully!")