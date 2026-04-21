import os

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODEL_PATH = "models/barrio_clf_model.pkl"
FEATURES = ["piso", "estrato", "preciom", "areaconst"]
TARGET = "barrio"


def main():
    os.makedirs("models", exist_ok=True)

    df = pd.read_csv("Dataset_Inmuebles.csv", sep=";")
    df = df.dropna(subset=FEATURES + [TARGET]).copy()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=15, weights="distance")),
        ]
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n=== Clasificaci\u00f3n de barrio ===")
    print("Variables:", FEATURES)
    print("Accuracy:", round(accuracy, 4))
    print("Barrios aprendidos:", y.nunique())

    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"Modelo guardado en {MODEL_PATH}")


if __name__ == "__main__":
    main()
