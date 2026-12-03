import argparse
import os
import subprocess  # nosec B404
import sys
from pathlib import Path

from prefect import flow, task

import main

PROJECT_DIR = Path(__file__).resolve().parent

# Fichiers concernés par les contrôles de qualité
PROJECT_FILES = [
    "model_pipeline.py",
    "main.py",
    "pipeline_prefect.py",
]


def ensure_project_directory():
    """Se placer dans le répertoire du projet."""
    os.chdir(PROJECT_DIR)


def run_command(command, description):
    """Exécuter une commande système et vérifier son résultat."""
    print(f"\n========== {description} ==========")

    subprocess.run(command, cwd=PROJECT_DIR, check=True)  # nosec B603

    print(f"{description} : OK")


# =====================================================
# 1. TASKS PRINCIPALES DU PIPELINE ML
# =====================================================


@task(name="prepare-data", persist_result=False)
def prepare_data_task():
    """Préparer les données."""
    return main.prepare_step()


@task(name="train-model", persist_result=False)
def train_model_task(data):
    """Entraîner les modèles."""
    return main.train_step(data)


@task(name="evaluate-model", persist_result=False)
def evaluate_model_task(model, data):
    """Évaluer le modèle."""
    return main.evaluate_step(model, data)


@task(name="save-model", persist_result=False)
def save_model_task(model, evaluation=None):
    """Sauvegarder le modèle."""
    return main.save_step(model, evaluation)


@task(name="load-model", persist_result=False)
def load_model_task():
    """Charger le modèle sauvegardé."""
    return main.load_step()


@task(name="predict-model", persist_result=False)
def predict_model_task(artifact, data):
    """Effectuer une prédiction."""
    return main.predict_step(artifact, data)


# =====================================================
# 2. TASKS D'INSTALLATION ET DE QUALITE DU CODE
# =====================================================


@task(name="install-dependencies")
def install_dependencies_task():
    """Installer les dépendances du projet."""

    requirements = PROJECT_DIR / "requirements.txt"

    if not requirements.exists():
        raise FileNotFoundError("requirements.txt introuvable.")

    run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            "requirements.txt",
        ],
        "INSTALLATION DES DEPENDANCES",
    )


@task(name="format-code")
def format_code_task():
    """Formater le code avec Black."""

    run_command(
        [
            sys.executable,
            "-m",
            "black",
            *PROJECT_FILES,
        ],
        "FORMATAGE BLACK",
    )


@task(name="code-quality")
def code_quality_task():
    """Vérifier la qualité du code avec Ruff."""

    run_command(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            *PROJECT_FILES,
        ],
        "ANALYSE DE QUALITE RUFF",
    )


@task(name="code-security")
def code_security_task():
    """Analyser la sécurité du code avec Bandit."""

    run_command(
        [
            sys.executable,
            "-m",
            "bandit",
            *PROJECT_FILES,
        ],
        "ANALYSE DE SECURITE BANDIT",
    )


@task(name="run-unit-tests")
def run_tests_task():
    """Exécuter les tests unitaires avec Pytest."""

    test_file = PROJECT_DIR / "test_model_pipeline.py"

    if not test_file.exists():
        raise FileNotFoundError("test_model_pipeline.py introuvable.")

    run_command(
        [
            sys.executable,
            "-m",
            "pytest",
            "test_model_pipeline.py",
            "-v",
        ],
        "EXECUTION DES TESTS PYTEST",
    )


# =====================================================
# 3. FLOW CODE
# =====================================================


@flow(name="code")
def code_flow():
    """Installer et contrôler la qualité du code."""

    ensure_project_directory()

    install_dependencies_task()
    format_code_task()
    code_quality_task()
    code_security_task()
    run_tests_task()

    print("\nFLOW CODE TERMINE AVEC SUCCES.")


# =====================================================
# 4. FLOW TRAIN
# =====================================================


@flow(name="train")
def train_flow():
    """Préparer les données et entraîner les modèles."""

    ensure_project_directory()

    data = prepare_data_task()
    results = train_model_task(data)

    print("\nFLOW TRAIN TERMINE AVEC SUCCES.")

    return results


# =====================================================
# 5. FLOW EVALUATE
# =====================================================


@flow(name="evaluate")
def evaluate_flow():
    """Charger et évaluer le modèle sauvegardé."""

    ensure_project_directory()

    data = prepare_data_task()
    artifact = load_model_task()
    evaluation = evaluate_model_task(artifact, data)

    print("\nFLOW EVALUATE TERMINE AVEC SUCCES.")

    return evaluation


# =====================================================
# 6. FLOW PREDICT
# =====================================================


@flow(name="predict")
def predict_flow():
    """Charger le modèle et effectuer une prédiction."""

    ensure_project_directory()

    data = prepare_data_task()
    artifact = load_model_task()
    prediction = predict_model_task(artifact, data)

    print("\nFLOW PREDICT TERMINE AVEC SUCCES.")

    return prediction


# =====================================================
# 7. FLOW ALL
# =====================================================


@flow(name="all")
def all_flow():
    """Exécuter les contrôles puis le pipeline ML complet."""

    ensure_project_directory()

    # Les contrôles doivent réussir avant le pipeline ML.
    code_flow()

    data = prepare_data_task()
    results = train_model_task(data)
    evaluation = evaluate_model_task(results, data)
    artifact = save_model_task(results, evaluation)

    print("\nFLOW ALL TERMINE AVEC SUCCES.")

    return artifact


# =====================================================
# 8. EXECUTION EN LIGNE DE COMMANDE
# =====================================================


def main_cli():
    parser = argparse.ArgumentParser(
        description="Pipeline MLOps Wine Quality avec Prefect"
    )

    parser.add_argument(
        "--flow",
        choices=[
            "all",
            "train",
            "entrainement",
            "evaluate",
            "code",
            "predict",
        ],
        required=True,
        help="Flow Prefect à exécuter",
    )

    args = parser.parse_args()

    flows = {
        "all": all_flow,
        "train": train_flow,
        "entrainement": train_flow,
        "evaluate": evaluate_flow,
        "code": code_flow,
        "predict": predict_flow,
    }

    flows[args.flow]()


if __name__ == "__main__":
    main_cli()
