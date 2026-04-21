import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score

os.makedirs("models", exist_ok=True)

# Leer CSV
df = pd.read_csv("Dataset_Inmuebles.csv", sep=";")

print("Columnas del dataset:")
print(df.columns.tolist())

# Eliminar nulos
df = df.dropna()

# Columnas reales de tu dataset
features = ["areaconst", "habitac", "banios"]
X = df[features]

# -------------------------
# MODELO DE REGRESION
# -------------------------
y_reg = df["preciom"]

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

reg_model = LinearRegression()
reg_model.fit(X_train_reg, y_train_reg)

y_pred_reg = reg_model.predict(X_test_reg)

print("\n=== REGRESION LINEAL ===")
print("R2:", r2_score(y_test_reg, y_pred_reg))
print("MAE:", mean_absolute_error(y_test_reg, y_pred_reg))
print("RMSE:", np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)))

joblib.dump(reg_model, "models/reg_model.pkl")

# -------------------------
# MODELO DE CLASIFICACION
# -------------------------
y_clf = df["tipo"]

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

clf_model = LogisticRegression(max_iter=1000)
clf_model.fit(X_train_clf, y_train_clf)

y_pred_clf = clf_model.predict(X_test_clf)

print("\n=== CLASIFICACION ===")
print("Accuracy:", accuracy_score(y_test_clf, y_pred_clf))

joblib.dump(clf_model, "models/clf_model.pkl")

print("\nModelos guardados en la carpeta models/")