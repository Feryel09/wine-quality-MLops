import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    PredefinedSplit,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

# =====================================================
# CONFIGURATION
# =====================================================

RANDOM_STATE = 42

DATA_DIR = "data"
MODEL_DIR = "models"

CSV_PATH = os.path.join(DATA_DIR, "winequality-red.csv")
PROCESSED_PATH = os.path.join(DATA_DIR, "processed_data.joblib")
RESULT_PATH = os.path.join(MODEL_DIR, "training_results.joblib")
EVALUATION_PATH = os.path.join(MODEL_DIR, "evaluation_results.joblib")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")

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


# =====================================================
# 1. PREPARE DATA
# =====================================================


def prepare_data():
    """Charge, prépare et sauvegarde les données Wine Quality."""

    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(CSV_PATH):
        print("Chargement du dataset local...")
        df = pd.read_csv(CSV_PATH, sep=";")
    else:
        print("Téléchargement du dataset depuis UCI...")
        df = pd.read_csv(DATA_URL, sep=";")
        df.to_csv(CSV_PATH, sep=";", index=False)

    df["quality_label"] = (df["quality"] >= 7).astype(int)

    X = df[FEATURES_FINAL]
    y = df["quality_label"]

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_tmp
    )

    X_all = pd.concat([X_train, X_val])
    y_all = pd.concat([y_train, y_val])

    test_fold = np.concatenate(
        [np.full(len(X_train), -1), np.zeros(len(X_val), dtype=int)]
    )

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
    print("Train :", len(X_train))
    print("Validation :", len(X_val))
    print("Test :", len(X_test))
    print("\nRépartition de la cible :")
    print(y.value_counts().sort_index())
    print("\nDonnées sauvegardées :", PROCESSED_PATH)

    return data


# =====================================================
# 2. TRAIN MODEL
# =====================================================


def _evaluate_candidate(model, X, y, name):
    """Calcule les métriques d'un modèle."""

    predictions = model.predict(X)

    return {
        "model": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
    }


def train_model(data=None):
    """Entraîne les modèles et sélectionne le meilleur sur validation."""

    if data is None:
        if not os.path.exists(PROCESSED_PATH):
            raise FileNotFoundError("Données introuvables. Lancez prepare_data().")
        data = joblib.load(PROCESSED_PATH)

    X_train = data["X_train"]
    X_val = data["X_val"]
    y_train = data["y_train"]
    y_val = data["y_val"]
    X_all = data["X_all"]
    y_all = data["y_all"]
    ps = data["ps"]
    features = data["features"]
    seed = data["random_state"]

    print("\n========== 1. RANDOM FOREST ==========")

    rf_grid_params = {
        "n_estimators": [100, 200, 400],
        "max_features": ["sqrt", "log2", 0.5],
        "min_samples_leaf": [1, 2, 5, 10],
    }

    rf_search = GridSearchCV(
        RandomForestClassifier(random_state=seed, n_jobs=-1),
        rf_grid_params,
        scoring="f1",
        cv=ps,
        refit=False,
        n_jobs=1,
    )

    rf_search.fit(X_all[features], y_all)
    rf_best_params = rf_search.best_params_

    rf_model = RandomForestClassifier(**rf_best_params, n_jobs=-1, random_state=seed)
    rf_model.fit(X_train[features], y_train)

    print("Meilleurs paramètres RF :", rf_best_params)

    print("\n========== 2. GRADIENT BOOSTING ==========")

    gb_base = GradientBoostingClassifier(random_state=seed)
    gb_base.fit(X_train[features], y_train)

    gb_grid_params = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.03, 0.1, 0.2],
        "max_depth": [2, 3, 4],
        "subsample": [0.7, 1.0],
        "min_samples_leaf": [1, 5],
    }

    gb_search = GridSearchCV(
        GradientBoostingClassifier(random_state=seed),
        gb_grid_params,
        scoring="f1",
        cv=ps,
        refit=False,
        n_jobs=1,
    )

    gb_search.fit(X_all[features], y_all)
    gb_best_params = gb_search.best_params_

    gb_tuned = GradientBoostingClassifier(**gb_best_params, random_state=seed)
    gb_tuned.fit(X_train[features], y_train)

    weights = compute_sample_weight("balanced", y_train)

    gb_bal = GradientBoostingClassifier(**gb_best_params, random_state=seed)
    gb_bal.fit(X_train[features], y_train, sample_weight=weights)

    print("Meilleurs paramètres GB :", gb_best_params)

    print("\n========== 3. SVM ==========")

    kernels = {
        "SVM linéaire": "linear",
        "SVM gaussien (RBF)": "rbf",
        "SVM polynomial": "poly",
    }

    svm_grids = {
        "linear": {
            "svc__C": [0.01, 0.1, 1, 10],
            "svc__class_weight": [None, "balanced"],
        },
        "rbf": {
            "svc__C": [0.1, 1, 10, 100],
            "svc__gamma": ["scale", 0.01, 0.1, 1],
            "svc__class_weight": [None, "balanced"],
        },
        "poly": {
            "svc__C": [0.1, 1, 10],
            "svc__degree": [2, 3],
            "svc__class_weight": [None, "balanced"],
        },
    }

    svm_models = {}
    svm_best_params = {}

    for label, kernel in kernels.items():

        print("\nRecherche :", label)

        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svc", SVC(kernel=kernel, random_state=seed)),
            ]
        )

        search = GridSearchCV(
            pipe, svm_grids[kernel], scoring="f1", cv=ps, refit=False, n_jobs=1
        )

        search.fit(X_all[features], y_all)

        svm_best_params[label] = search.best_params_

        best_svm = clone(pipe).set_params(**search.best_params_)
        best_svm.fit(X_train[features], y_train)

        svm_models[label] = best_svm

        print("Paramètres :", search.best_params_)

    print("\n========== 4. RANDOM FOREST ÉQUILIBRÉ ==========")

    rf_bal = RandomForestClassifier(
        **rf_best_params,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed
    )
    rf_bal.fit(X_train[features], y_train)

    print("\n========== 5. STACKING V1 ==========")

    base_learners1 = [
        ("rf", RandomForestClassifier(**rf_best_params, n_jobs=-1, random_state=seed)),
        ("gb", GradientBoostingClassifier(n_estimators=100, random_state=seed)),
        (
            "svc",
            make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
        ),
        ("dt", DecisionTreeClassifier(max_depth=4, random_state=seed)),
    ]

    stack1 = StackingClassifier(
        estimators=base_learners1,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1,
    )

    stack1.fit(X_train[features], y_train)

    print("\n========== 6. STACKING V2 ==========")

    base_learners2 = [
        (
            "rf_bal",
            RandomForestClassifier(
                **rf_best_params,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed
            ),
        ),
        ("gb", GradientBoostingClassifier(**gb_best_params, random_state=seed)),
        ("svm_lin", clone(svm_models["SVM linéaire"])),
        ("svm_rbf", clone(svm_models["SVM gaussien (RBF)"])),
        ("svm_poly", clone(svm_models["SVM polynomial"])),
    ]

    meta_model = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )

    stack2 = StackingClassifier(
        estimators=base_learners2,
        final_estimator=meta_model,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
        stack_method="auto",
        passthrough=False,
        n_jobs=1,
    )

    stack2.fit(X_train[features], y_train)

    print("\n========== 7. COMPARAISON FINALE ==========")

    candidates = {
        "RF sans 5 variables faibles": rf_model,
        "RF équilibré (balanced_subsample)": rf_bal,
        "Boosting (GB, paramètres par défaut)": gb_base,
        "Boosting réglé (GB)": gb_tuned,
        "Boosting réglé + poids équilibrés": gb_bal,
        "Stacking v1 (RF + GB + SVC + DT)": stack1,
        "Stacking v2 (RF équilibré + GB + 3 SVM)": stack2,
        **svm_models,
    }

    final_table = (
        pd.DataFrame(
            [
                _evaluate_candidate(model, X_val[features], y_val, name)
                for name, model in candidates.items()
            ]
        )
        .set_index("model")
        .sort_values("f1", ascending=False)
    )

    print("\nRésultats sur la validation :")
    print(final_table.round(4).to_string())

    best_name = final_table["f1"].idxmax()
    best_model = candidates[best_name]

    print("\nModèle sélectionné :", best_name)
    print("F1 validation :", round(final_table.loc[best_name, "f1"], 4))

    results = {
        "candidates": candidates,
        "best_name": best_name,
        "best_model": best_model,
        "final_table": final_table,
        "features": features,
        "rf_best_params": rf_best_params,
        "gb_best_params": gb_best_params,
        "svm_best_params": svm_best_params,
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(results, RESULT_PATH)

    print("\nRésultats sauvegardés :", RESULT_PATH)

    return results


# =====================================================
# 3. EVALUATE MODEL
# =====================================================


def evaluate_model(model, data):
    """Évalue le meilleur modèle sur le jeu de test."""

    X_test = data["X_test"]
    y_test = data["y_test"]
    features = data["features"]

    # Accepter les résultats d'entraînement ou l'artefact sauvegardé
    if isinstance(model, dict):
        if "best_model" in model:
            best_model = model["best_model"]
            best_name = model["best_name"]
            final_table = model["final_table"]
        else:
            best_model = model["model"]
            best_name = model["model_name"]
            final_table = None
    else:
        best_model = model
        best_name = type(model).__name__
        final_table = None

    y_pred = best_model.predict(X_test[features])

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    print("\n========== ÉVALUATION DU MODÈLE ==========")
    print("Modèle :", best_name)
    print("Accuracy  :", round(accuracy, 4))
    print("Precision :", round(precision, 4))
    print("Recall    :", round(recall, 4))
    print("F1        :", round(f1, 4))

    print("\nRapport de classification :")
    print(
        classification_report(
            y_test, y_pred, labels=[0, 1], target_names=["bad", "good"], zero_division=0
        )
    )

    print("\nMatrice de confusion :")
    print(
        pd.DataFrame(
            cm, index=["Réel bad", "Réel good"], columns=["Prédit bad", "Prédit good"]
        )
    )

    f1_val = None
    gap = None

    if final_table is not None:
        f1_val = final_table.loc[best_name, "f1"]
        gap = f1 - f1_val

        print("\nF1 validation :", round(f1_val, 4))
        print("F1 test       :", round(f1, 4))
        print("Écart         :", round(gap, 4))

        if abs(gap) <= 0.05:
            print("L'écart validation-test est faible.")
        else:
            print("L'écart validation-test est notable.")

    evaluation = {
        "model_name": best_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_validation": f1_val,
        "gap": gap,
        "confusion_matrix": cm,
        "y_test": y_test,
        "y_pred": y_pred,
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(evaluation, EVALUATION_PATH)

    print("\nÉvaluation sauvegardée :", EVALUATION_PATH)

    return evaluation


# =====================================================
# 4. SAVE MODEL
# =====================================================


def save_model(model, evaluation=None):
    """Sauvegarde le meilleur modèle et ses informations."""

    if isinstance(model, dict) and "best_model" in model:
        results = model
        best_model = results["best_model"]
        best_name = results["best_name"]
        features = results["features"]
        validation_f1 = float(results["final_table"].loc[best_name, "f1"])

    elif isinstance(model, dict) and "model" in model:
        artifact = model
        best_model = artifact["model"]
        best_name = artifact["model_name"]
        features = artifact["features"]
        validation_f1 = artifact.get("validation_f1")

    else:
        raise ValueError("Le modèle doit provenir de train_model() " "ou load_model().")

    if evaluation is None and os.path.exists(EVALUATION_PATH):
        evaluation = joblib.load(EVALUATION_PATH)

    test_metrics = {}

    if evaluation is not None:
        test_metrics = {
            "accuracy": evaluation["accuracy"],
            "precision": evaluation["precision"],
            "recall": evaluation["recall"],
            "f1": evaluation["f1"],
        }

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "features": features,
        "validation_f1": validation_f1,
        "test_metrics": test_metrics,
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    print("\nModèle sauvegardé avec succès.")
    print("Nom :", best_name)
    print("Fichier :", MODEL_PATH)

    return artifact


# =====================================================
# 5. LOAD MODEL
# =====================================================


def load_model():
    """Recharge le modèle sauvegardé."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Modèle introuvable. Lancez d'abord " "save_model().")

    artifact = joblib.load(MODEL_PATH)

    print("\nModèle rechargé avec succès.")
    print("Nom :", artifact["model_name"])
    print("Variables :", artifact["features"])

    if artifact["validation_f1"] is not None:
        print("F1 validation :", round(artifact["validation_f1"], 4))

    if artifact["test_metrics"]:
        print("F1 test :", round(artifact["test_metrics"]["f1"], 4))

    return artifact
