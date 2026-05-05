import pandas as pd
import joblib
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# ---------------------------
# Step 1: Load Dataset
# ---------------------------
data = pd.read_csv("datasets/miniproj3.csv")

# Clean column names
data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")

print("Columns:", data.columns.tolist())

# ---------------------------
# Step 2: Split Features & Target
# ---------------------------
X = data.drop("disease", axis=1)
y = data["disease"].astype("category")

# ---------------------------
# Step 3: Label Encoding
# ---------------------------
# Save mapping for decoding later
label_mapping = dict(enumerate(y.cat.categories))

# Convert disease names → numbers
y_encoded = y.cat.codes

print("\nLabel Mapping:")
for k, v in label_mapping.items():
    print(f"{k} → {v}")

# ---------------------------
# Step 4: Handle Missing Values
# ---------------------------
X = X.fillna(X.mean(numeric_only=True))

# ---------------------------
# Step 5: Feature Scaling
# ---------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# Step 6: Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42
)

# ---------------------------
# Step 7: Model Training
# ---------------------------
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ---------------------------
# Step 8: Evaluation
# ---------------------------
y_pred = model.predict(X_test)

print("\nModel Evaluation:\n")
print(classification_report(y_test, y_pred))

# ---------------------------
# Step 9: Sample Prediction
# ---------------------------
sample = X_test[0].reshape(1, -1)

pred_class = model.predict(sample)[0]
pred_prob = model.predict_proba(sample)[0]

# Decode disease name
disease_name = label_mapping[pred_class]
confidence = max(pred_prob)

print("\nPrediction on sample:")
print("Predicted Disease:", disease_name)
print("Confidence:", confidence)

# ---------------------------
# Step 10: Top 2 Predictions (Advanced)
# ---------------------------
print("\nTop Possible Diseases:")
top_indices = np.argsort(pred_prob)[-2:]

for i in reversed(top_indices):
    print(f"{label_mapping[i]} : {pred_prob[i]}")

# ---------------------------
# Step 11: Save Model Files
# ---------------------------
joblib.dump(model, "models/disease_model.pkl")
joblib.dump(scaler, "models/disease_scaler.pkl")
joblib.dump(label_mapping, "models/label_mapping.pkl")

print("\nDisease Prediction Model Saved Successfully!")