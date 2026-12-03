import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, PredefinedSplit

RANDOM_STATE = 42

DATA_DIR = "data"
CSV_PATH = os.path.join(DATA_DIR, "winequality-red.csv")
PROCESSED_PATH = os.path.join(DATA_DIR, "processed_data.joblib")

DATA_URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/wine-quality/winequality-red.csv"
)

FEATURES_FINAL = [
    "volatile acidity",
    "citric acid",
    "total sulfur dioxide",
    "density",
    "sulphates",
    "alcohol",
]


def load_dataset():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CSV_PATH):
        print("Chargement du dataset local...")
        df = pd.read_csv(CSV_PATH, sep=";")
    else:
        print("Téléchargement du dataset depuis UCI...")
        df = pd.read_csv(DATA_URL, sep=";")
        df.to_csv(CSV_PATH, sep=";", index=False)
        print("Dataset sauvegardé dans :", CSV_PATH)

    return df


def prepare_data():
    df = load_dataset()

    df["quality_label"] = (df["quality"] >= 7).astype(int)

    X = df[FEATURES_FINAL]
    y = df["quality_label"]

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20,
        random_state=RANDOM_STATE, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25,
        random_state=RANDOM_STATE, stratify=y_tmp
    )

    X_all = pd.concat([X_train, X_val])
    y_all = pd.concat([y_train, y_val])

    test_fold = np.concatenate([
        np.full(len(X_train), -1),
        np.zeros(len(X_val), dtype=int)
    ])

    ps = PredefinedSplit(test_fold=test_fold)

    data = {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "X_all": X_all,
        "y_all": y_all,
        "ps": ps,
        "features": FEATURES_FINAL,
        "random_state": RANDOM_STATE,
    }

    joblib.dump(data, PROCESSED_PATH)

    print("\nPréparation terminée.")
    print("Nombre total de lignes :", len(df))
    print("Variables utilisées :", FEATURES_FINAL)
    print("\nRépartition des données :")
    print("Train      :", len(X_train))
    print("Validation :", len(X_val))
    print("Test       :", len(X_test))
    print("\nRépartition de la cible :")
    print(y.value_counts().sort_index())
    print("\nFichier sauvegardé :", PROCESSED_PATH)

    return data


if __name__ == "__main__":
    prepare_data()
