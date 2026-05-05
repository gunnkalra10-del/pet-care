import pandas as pd
import joblib

# ML imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# ---------------------------
# Step 1: Load Dataset
# ---------------------------
data = pd.read_csv("datasets/miniproj1.csv")

# Clean column names
data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")

# ---------------------------
# Step 2: Split Features & Target
# ---------------------------
X = data.drop("health_score", axis=1)  # input features
y = data["health_score"]              # output

# ---------------------------
# Step 3: Feature Scaling
# ---------------------------
# ML Concept: Scaling makes all features comparable
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# Step 4: Train-Test Split
# ---------------------------
# ML Concept: Avoid overfitting
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ---------------------------
# Step 5: Model Training
# ---------------------------
# ML Concept: Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------
# Step 6: Save Model
# ---------------------------
joblib.dump(model, "models/health_model.pkl")
joblib.dump(scaler, "models/health_scaler.pkl")

print(" Health Score Model Ready")