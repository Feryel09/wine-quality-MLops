import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

# =====================================================
# FONCTIONS UTILISÉES PAR PREFECT
# =====================================================


def prepare_step():
    """Préparer les données."""
    print("\n========== PREPARATION DES DONNEES ==========")
    return prepare_data()


def train_step(data):
    """Entraîner et sélectionner le meilleur modèle."""
    print("\n========== ENTRAINEMENT DU MODELE ==========")
    return train_model(data)


def evaluate_step(model, data):
    """Évaluer le modèle sur les données de test."""
    print("\n========== EVALUATION DU MODELE ==========")
    return evaluate_model(model, data)


def save_step(model, evaluation=None):
    """Sauvegarder le modèle et ses métriques."""
    print("\n========== SAUVEGARDE DU MODELE ==========")
    return save_model(model, evaluation)


def load_step():
    """Charger le modèle sauvegardé."""
    print("\n========== CHARGEMENT DU MODELE ==========")
    return load_model()


def predict_step(artifact, data, sample_index=0):
    """Effectuer une prédiction sur un échantillon du jeu de test."""

    model = artifact["model"]
    features = artifact["features"]

    if sample_index < 0 or sample_index >= len(data["X_test"]):
        raise IndexError("Indice de l'échantillon invalide.")

    sample = data["X_test"].iloc[[sample_index]][features]

    prediction = model.predict(sample)[0]

    result = {
        "sample_index": sample_index,
        "prediction": int(prediction),
        "predicted_quality": ("Good quality" if prediction == 1 else "Bad quality"),
    }

    print("\n========== PREDICTION ==========")
    print("Echantillon :", sample_index)
    print("Prédiction :", result["predicted_quality"])

    return result


# =====================================================
# INTERFACE EN LIGNE DE COMMANDE
# =====================================================


def main():

    parser = argparse.ArgumentParser(
        description="Pipeline Machine Learning - Wine Quality"
    )

    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--load", action="store_true")
    parser.add_argument("--predict", action="store_true")

    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
        return

    if args.prepare:
        prepare_step()

    if args.train:
        data = prepare_step()
        results = train_step(data)
        save_step(results)

    if args.evaluate:
        data = prepare_step()
        artifact = load_step()
        evaluate_step(artifact, data)

    if args.save:
        data = prepare_step()
        results = train_step(data)
        evaluation = evaluate_step(results, data)
        save_step(results, evaluation)

    if args.load:
        artifact = load_step()
        print("\nLe modèle est prêt pour effectuer des prédictions.")

    if args.predict:
        data = prepare_step()
        artifact = load_step()
        predict_step(artifact, data)


if __name__ == "__main__":
    main()
