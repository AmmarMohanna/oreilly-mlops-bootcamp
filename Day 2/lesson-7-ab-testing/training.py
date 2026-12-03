import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import pickle
import os

# Load the dataset
dataset = 'diabetes_prediction_dataset.csv'
df = pd.read_csv(dataset)

# Keep duplicate examples out of the holdout set.
df = df.dropna().drop_duplicates()
train_df, holdout = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["diabetes"]
)
X_train = train_df.drop(columns="diabetes")
y_train = train_df["diabetes"]

# Encode categorical features
encoders = {} 
for col in ["gender", "smoking_history"]:
    le = LabelEncoder()
    X_train[col] = le.fit_transform(X_train[col])
    encoders[col] = le

# Identify numerical and categorical columns
numerical_features = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
other_features = [col for col in X_train.columns if col not in numerical_features]

# Scale numerical columns only
scaler = StandardScaler()
X_train_num_scaled = scaler.fit_transform(X_train[numerical_features])

# Recombine numerical and categorical
X_train_scaled = pd.DataFrame(X_train_num_scaled, columns=numerical_features, index=X_train.index)
X_train_scaled[other_features] = X_train[other_features]

# Initialize the SMOTE object for class balancing
smt = SMOTE(random_state=42)
X_train_bal, y_train_bal = smt.fit_resample(X_train_scaled, y_train)

# Create models folder if needed
os.makedirs("models", exist_ok=True)

# Train Logistic Regression model
model_a = LogisticRegression(max_iter=1000)
model_a.fit(X_train_bal, y_train_bal)

# Train Random Forest model
model_b = RandomForestClassifier(n_estimators=100, random_state=42)
model_b.fit(X_train_bal, y_train_bal)

# Save models and scaler
with open("models/model_a.pkl", "wb") as f:
    pickle.dump(model_a, f)

with open("models/model_b.pkl", "wb") as f:
    pickle.dump(model_b, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Save encoders
for feature, le in encoders.items():
    with open(f"models/encoder_{feature}.pkl", "wb") as f:
        pickle.dump(le, f)

holdout.to_csv("models/holdout.csv", index=False)
print("Saved both models, the scaler, the encoders, and the holdout data.")
