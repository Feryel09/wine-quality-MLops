import os
import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


DATA_PATH = "data/processed_data.joblib"
MODEL_PATH = "models/training_results.joblib"
EVALUATION_PATH = "models/evaluation_results.joblib"


def evaluate_best_model():

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Fichier processed_data.joblib introuvable.")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Résultats d'entraînement introuvables. "
            "Lancez d'abord python model_training.py"
        )

    data = joblib.load(DATA_PATH)
    results = joblib.load(MODEL_PATH)

    X_test = data["X_test"]
    y_test = data["y_test"]
    X_val = data["X_val"]
    y_val = data["y_val"]

    features = results["features"]
    best_name = results["best_name"]
    best_model = results["best_model"]
    final_table = results["final_table"]

    # Évaluation sur le test : aucune ré-optimisation du modèle
    y_pred = best_model.predict(X_test[features])

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    f1_val = final_table.loc[best_name, "f1"]
    gap = f1 - f1_val

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    print("\n========== MODÈLE FINAL ==========")
    print("Modèle sélectionné :", best_name)

    print("\n========== RÉSULTATS SUR LE TEST ==========")
    print("Accuracy  :", round(accuracy, 4))
    print("Precision :", round(precision, 4))
    print("Recall    :", round(recall, 4))
    print("F1        :", round(f1, 4))

    print("\n========== RAPPORT DE CLASSIFICATION ==========")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["bad", "good"],
            zero_division=0
        )
    )

    print("\n========== MATRICE DE CONFUSION ==========")
    print(pd.DataFrame(
        cm,
        index=["Réel bad", "Réel good"],
        columns=["Prédit bad", "Prédit good"]
    ))

    print("\n========== INTERPRÉTATION ==========")
    print(f"Bons vins détectés : {tp} sur {tp + fn}")
    print(f"Faux positifs : {fp}")
    print(f"F1 validation : {f1_val:.4f}")
    print(f"F1 test       : {f1:.4f}")
    print(f"Écart         : {gap:+.4f}")

    if abs(gap) <= 0.05:
        print("L'écart validation-test est faible.")
    else:
        print(
            "L'écart validation-test est notable. "
            "Les résultats peuvent être sensibles à la taille du jeu de test."
        )

    evaluation = {
        "model_name": best_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f1_validation": f1_val,
        "confusion_matrix": cm,
        "y_test": y_test,
        "y_pred": y_pred
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump(evaluation, EVALUATION_PATH)

    print("\nÉvaluation sauvegardée dans :", EVALUATION_PATH)

    return evaluation


if __name__ == "__main__":
    evaluate_best_model()
