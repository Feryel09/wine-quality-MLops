import os
import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.utils.class_weight import compute_sample_weight

DATA_PATH = "data/processed_data.joblib"
RESULT_PATH = "models/training_results.joblib"


def evaluate(model, X, y, name):
    """Calcule les métriques de classification."""

    predictions = model.predict(X)

    return {
        "model": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0)
    }


def train_models():
    """Entraîne les modèles et sélectionne le meilleur sur la validation."""

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            "Données préparées introuvables. Lancez d'abord : "
            "python data_preparation.py"
        )

    data = joblib.load(DATA_PATH)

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
        "min_samples_leaf": [1, 2, 5, 10]
    }

    rf_search = GridSearchCV(
        RandomForestClassifier(random_state=seed, n_jobs=-1),
        rf_grid_params,
        scoring="f1",
        cv=ps,
        refit=False,
        n_jobs=1
    )

    rf_search.fit(X_all[features], y_all)
    rf_best_params = rf_search.best_params_

    print("Meilleurs paramètres RF :", rf_best_params)
    print("Meilleur F1 RF :", round(rf_search.best_score_, 4))

    rf_model = RandomForestClassifier(
        **rf_best_params,
        n_jobs=-1,
        random_state=seed
    )
    rf_model.fit(X_train[features], y_train)

    print("\n========== 2. GRADIENT BOOSTING ==========")

    gb_base = GradientBoostingClassifier(random_state=seed)
    gb_base.fit(X_train[features], y_train)

    gb_grid_params = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.03, 0.1, 0.2],
        "max_depth": [2, 3, 4],
        "subsample": [0.7, 1.0],
        "min_samples_leaf": [1, 5]
    }

    gb_search = GridSearchCV(
        GradientBoostingClassifier(random_state=seed),
        gb_grid_params,
        scoring="f1",
        cv=ps,
        refit=False,
        n_jobs=1
    )

    gb_search.fit(X_all[features], y_all)
    gb_best_params = gb_search.best_params_

    print("Meilleurs paramètres GB :", gb_best_params)
    print("Meilleur F1 GB :", round(gb_search.best_score_, 4))

    gb_tuned = GradientBoostingClassifier(
        **gb_best_params,
        random_state=seed
    )
    gb_tuned.fit(X_train[features], y_train)

    weights = compute_sample_weight("balanced", y_train)

    gb_bal = GradientBoostingClassifier(
        **gb_best_params,
        random_state=seed
    )
    gb_bal.fit(X_train[features], y_train, sample_weight=weights)

    print("\n========== 3. SVM ==========")

    kernels = {
        "SVM linéaire": "linear",
        "SVM gaussien (RBF)": "rbf",
        "SVM polynomial": "poly"
    }

    svm_grids = {
        "linear": {
            "svc__C": [0.01, 0.1, 1, 10],
            "svc__class_weight": [None, "balanced"]
        },
        "rbf": {
            "svc__C": [0.1, 1, 10, 100],
            "svc__gamma": ["scale", 0.01, 0.1, 1],
            "svc__class_weight": [None, "balanced"]
        },
        "poly": {
            "svc__C": [0.1, 1, 10],
            "svc__degree": [2, 3],
            "svc__class_weight": [None, "balanced"]
        }
    }

    svm_models = {}
    svm_best_params = {}

    for label, kernel in kernels.items():
        print("\nRecherche :", label)

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(kernel=kernel, random_state=seed))
        ])

        search = GridSearchCV(
            pipe,
            svm_grids[kernel],
            scoring="f1",
            cv=ps,
            refit=False,
            n_jobs=1
        )

        search.fit(X_all[features], y_all)

        svm_best_params[label] = search.best_params_

        best_svm = clone(pipe).set_params(**search.best_params_)
        best_svm.fit(X_train[features], y_train)

        svm_models[label] = best_svm

        print("Paramètres :", search.best_params_)
        print("Meilleur F1 :", round(search.best_score_, 4))

    print("\n========== 4. RANDOM FOREST ÉQUILIBRÉ ==========")

    rf_bal = RandomForestClassifier(
        **rf_best_params,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed
    )
    rf_bal.fit(X_train[features], y_train)

    print("\n========== 5. STACKING V1 ==========")

    def build_stack1(stack_seed=seed):
        base_learners = [
            (
                "rf",
                RandomForestClassifier(
                    **rf_best_params,
                    n_jobs=-1,
                    random_state=stack_seed
                )
            ),
            (
                "gb",
                GradientBoostingClassifier(
                    n_estimators=100,
                    random_state=stack_seed
                )
            ),
            (
                "svc",
                make_pipeline(
                    StandardScaler(),
                    SVC(probability=True, random_state=stack_seed)
                )
            ),
            (
                "dt",
                DecisionTreeClassifier(
                    max_depth=4,
                    random_state=stack_seed
                )
            )
        ]

        return StackingClassifier(
            estimators=base_learners,
            final_estimator=LogisticRegression(max_iter=1000),
            cv=StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=stack_seed
            ),
            stack_method="predict_proba",
            passthrough=False,
            n_jobs=1
        )

    stack1 = build_stack1()
    stack1.fit(X_train[features], y_train)

    print("\n========== 6. STACKING V2 ==========")

    def build_stack2(stack_seed=seed):
        base_learners = [
            (
                "rf_bal",
                RandomForestClassifier(
                    **rf_best_params,
                    class_weight="balanced_subsample",
                    n_jobs=-1,
                    random_state=stack_seed
                )
            ),
            (
                "gb",
                GradientBoostingClassifier(
                    **gb_best_params,
                    random_state=stack_seed
                )
            ),
            ("svm_lin", clone(svm_models["SVM linéaire"])),
            ("svm_rbf", clone(svm_models["SVM gaussien (RBF)"])),
            ("svm_poly", clone(svm_models["SVM polynomial"]))
        ]

        meta_model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000
            )
        )

        return StackingClassifier(
            estimators=base_learners,
            final_estimator=meta_model,
            cv=StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=stack_seed
            ),
            stack_method="auto",
            passthrough=False,
            n_jobs=1
        )

    stack2 = build_stack2()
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
        **svm_models
    }

    final_table = pd.DataFrame([
        evaluate(model, X_val[features], y_val, name)
        for name, model in candidates.items()
    ]).set_index("model").sort_values("f1", ascending=False)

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
        "svm_best_params": svm_best_params
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump(results, RESULT_PATH)

    print("\nRésultats sauvegardés dans :", RESULT_PATH)

    return results


if __name__ == "__main__":
    train_models()
