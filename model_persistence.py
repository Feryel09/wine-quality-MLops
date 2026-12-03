import os
import argparse
import joblib

RESULT_PATH = "models/training_results.joblib"
EVALUATION_PATH = "models/evaluation_results.joblib"
MODEL_PATH = "models/best_model.joblib"
DATA_PATH = "data/processed_data.joblib"


def save_model():
    """Sauvegarde le meilleur modèle et ses informations."""

    if not os.path.exists(RESULT_PATH):
        raise FileNotFoundError(
            "Résultats d'entraînement introuvables. "
            "Lancez python model_training.py"
        )

    if not os.path.exists(EVALUATION_PATH):
        raise FileNotFoundError(
            "Résultats d'évaluation introuvables. "
            "Lancez python model_evaluation.py"
        )

    results = joblib.load(RESULT_PATH)
    evaluation = joblib.load(EVALUATION_PATH)

    artifact = {
        "model": results["best_model"],
        "model_name": results["best_name"],
        "features": results["features"],
        "validation_f1": float(
            results["final_table"].loc[results["best_name"], "f1"]
        ),
        "test_metrics": {
            "accuracy": evaluation["accuracy"],
            "precision": evaluation["precision"],
            "recall": evaluation["recall"],
            "f1": evaluation["f1"]
        }
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)

    print("\nModèle sauvegardé avec succès.")
    print("Nom :", artifact["model_name"])
    print("Fichier :", MODEL_PATH)


def load_model():
    """Recharge le modèle sauvegardé."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Modèle introuvable. Lancez d'abord : "
            "python model_persistence.py --save"
        )

    artifact = joblib.load(MODEL_PATH)

    print("\nModèle rechargé avec succès.")
    print("Nom :", artifact["model_name"])
    print("Variables :", artifact["features"])
    print("F1 validation :", round(artifact["validation_f1"], 4))
    print("F1 test :", round(artifact["test_metrics"]["f1"], 4))

    return artifact


def test_loaded_model():
    """Vérifie les prédictions du modèle après rechargement."""

    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Données préparées introuvables.")

    data = joblib.load(DATA_PATH)
    artifact = load_model()

    model = artifact["model"]
    features = artifact["features"]

    # On utilise une observation du jeu de test pour vérifier
    # le fonctionnement du modèle rechargé.
    sample = data["X_test"][features].iloc[[0]]

    prediction = model.predict(sample)[0]

    print("\n========== TEST DU MODÈLE RECHARGÉ ==========")
    print("Valeurs utilisées :")
    print(sample.to_string(index=False))
    print("\nPrédiction :", "good" if prediction == 1 else "bad")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Sauvegarde et rechargement du modèle Wine Quality"
    )

    parser.add_argument(
        "--save",
        action="store_true",
        help="Sauvegarder le meilleur modèle"
    )

    parser.add_argument(
        "--load",
        action="store_true",
        help="Recharger le modèle et tester une prédiction"
    )

    args = parser.parse_args()

    if args.save:
        save_model()
    elif args.load:
        test_loaded_model()
    else:
        parser.print_help()
