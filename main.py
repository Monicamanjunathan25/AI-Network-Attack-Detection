import pandas as pd
import numpy as np
import glob
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("NETWORK ATTACK DETECTION")
print("Loading all dataset files...")

files = glob.glob("dataset/*.csv")

if not files:
    raise SystemExit("Dataset files not found!")

dataframes = []

for file in files:
    print("Loading:", file)
    temp = pd.read_csv(file, nrows=50000, encoding="latin1")
    temp.columns = temp.columns.str.strip()
    dataframes.append(temp)

df = pd.concat(dataframes, ignore_index=True)
print("Combined dataset shape:", df.shape)

if "Label" not in df.columns:
    raise SystemExit("Label column not found!")

df["Label"] = df["Label"].astype(str).str.strip()
y = (df["Label"].str.upper() != "BENIGN").astype(int)

X = df.drop(columns=["Label"])
X = X.select_dtypes(include=[np.number])
X = X.replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=1, how="all")
X = X.fillna(X.median())
X = X.loc[:, X.nunique() > 1]

features = X.columns.tolist()

if len(features) == 0:
    raise SystemExit("No usable numeric features found!")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(
    max_iter=2000, class_weight="balanced"
)

model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)

print("\nMODEL TRAINING COMPLETED!")
print("Accuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

joblib.dump(model, "network_attack_model.pkl")
joblib.dump(features, "model_features.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel, features and scaler saved successfully!")