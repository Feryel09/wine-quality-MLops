import os
import numpy as np
import pandas as pd
import pytest
import model_pipeline as mp

from unittest.mock import patch, MagicMock


# =====================================================
# 1. TESTS prepare_data()
# =====================================================

def test_prepare_data_normal():
    df = pd.DataFrame({
        "volatile acidity": [0.5, 0.6, 0.4, 0.7, 0.3, 0.8, 0.5, 0.6, 0.4, 0.7],
        "citric acid": [0.2, 0.1, 0.3, 0.1, 0.4, 0.2, 0.3, 0.2, 0.1, 0.4],
        "total sulfur dioxide": [30, 40, 20, 50, 25, 60, 35, 45, 22, 55],
        "density": [0.99, 0.98, 0.99, 0.98, 0.99, 0.98, 0.99, 0.98, 0.99, 0.98],
        "sulphates": [0.6, 0.5, 0.7, 0.4, 0.8, 0.5, 0.6, 0.5, 0.7, 0.4],
        "alcohol": [10, 11, 12, 9, 13, 10, 11, 12, 9, 13],
        "quality": [5, 7, 6, 8, 5, 7, 6, 8, 5, 7]
    })

    with patch.object(mp.os.path, "exists", return_value=True), \
         patch.object(mp.pd, "read_csv", return_value=df), \
         patch.object(mp.joblib, "dump"):

        data = mp.prepare_data()

    assert "X_train" in data
    assert "X_val" in data
    assert "X_test" in data
    assert "y_train" in data
    assert "y_test" in data

    total = (
        len(data["X_train"])
        + len(data["X_val"])
        + len(data["X_test"])
    )

    assert total == 10

def test_prepare_data_missing_required_column():
    df = pd.DataFrame({"quality": [5, 6, 7]})

    with patch.object(mp.os.path, "exists", return_value=True), \
         patch.object(mp.pd, "read_csv", return_value=df), \
         patch.object(mp.joblib, "dump"):

        with pytest.raises(KeyError):
            mp.prepare_data()


# =====================================================
# 2. TESTS _evaluate_candidate()
# =====================================================

def test_evaluate_candidate_normal():
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 1, 0])

    y = np.array([0, 1, 0, 0])

    result = mp._evaluate_candidate(model, np.zeros((4, 2)), y, "Test Model")

    assert result["model"] == "Test Model"
    assert 0 <= result["accuracy"] <= 1
    assert 0 <= result["precision"] <= 1
    assert 0 <= result["recall"] <= 1
    assert 0 <= result["f1"] <= 1


def test_evaluate_candidate_empty_data():
    model = MagicMock()
    model.predict.return_value = np.array([])

    with pytest.raises(ValueError):
        mp._evaluate_candidate(model, np.empty((0, 2)), np.array([]), "Empty")


# =====================================================
# 3. TESTS train_model()
# =====================================================

def test_train_model_missing_processed_data():
    with patch.object(mp.os.path, "exists", return_value=False):
        with pytest.raises(FileNotFoundError):
            mp.train_model()


def test_train_model_missing_data_key():
    with pytest.raises(KeyError):
        mp.train_model({})

def test_train_model_normal():
    """Teste le fonctionnement normal de train_model sans entraînements réels."""

    data = {
        "X_train": pd.DataFrame({
            "feature1": [1, 2, 3, 4],
            "feature2": [4, 3, 2, 1]
        }),
        "X_val": pd.DataFrame({
            "feature1": [5, 6],
            "feature2": [2, 3]
        }),
        "y_train": np.array([0, 1, 0, 1]),
        "y_val": np.array([0, 1]),
        "X_all": pd.DataFrame({
            "feature1": [1, 2, 3, 4, 5, 6],
            "feature2": [4, 3, 2, 1, 2, 3]
        }),
        "y_all": np.array([0, 1, 0, 1, 0, 1]),
        "ps": MagicMock(),
        "features": ["feature1", "feature2"],
        "random_state": 42
    }

    fake_search = MagicMock()
    fake_search.best_params_ = {}

    fake_metric = {
        "accuracy": 0.80,
        "precision": 0.80,
        "recall": 0.80,
        "f1": 0.70
    }

    def fake_evaluate(model, X, y, name):
        return {
            "model": name,
            **fake_metric,
            "f1": 0.90 if name == "RF sans 5 variables faibles" else 0.70
        }

    with patch.object(mp, "GridSearchCV", return_value=fake_search), \
         patch.object(mp, "RandomForestClassifier", return_value=MagicMock()), \
         patch.object(mp, "GradientBoostingClassifier", return_value=MagicMock()), \
         patch.object(mp, "SVC", return_value=MagicMock()), \
         patch.object(mp, "DecisionTreeClassifier", return_value=MagicMock()), \
         patch.object(mp, "LogisticRegression", return_value=MagicMock()), \
         patch.object(mp, "Pipeline", return_value=MagicMock()), \
         patch.object(mp, "make_pipeline", return_value=MagicMock()), \
         patch.object(mp, "StackingClassifier", return_value=MagicMock()), \
         patch.object(mp, "StratifiedKFold", return_value=MagicMock()), \
         patch.object(mp, "clone", return_value=MagicMock()), \
         patch.object(mp, "compute_sample_weight", return_value=np.ones(4)), \
         patch.object(mp, "_evaluate_candidate", side_effect=fake_evaluate), \
         patch.object(mp.os, "makedirs"), \
         patch.object(mp.joblib, "dump") as mock_dump:

        results = mp.train_model(data)

    # Vérifier la structure des résultats
    assert "candidates" in results
    assert "best_model" in results
    assert "best_name" in results
    assert "final_table" in results

    # Vérifier que les 10 modèles candidats ont été comparés
    assert len(results["candidates"]) == 10

    # Vérifier la sélection du meilleur modèle
    assert results["best_name"] == "RF sans 5 variables faibles"

    # Vérifier la sauvegarde des résultats
    mock_dump.assert_called_once()



# =====================================================
# 4. TESTS evaluate_model()
# =====================================================

def test_evaluate_model_normal():
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0, 1])

    data = {
        "X_test": pd.DataFrame({"feature": [1, 2, 3, 4]}),
        "y_test": pd.Series([0, 1, 1, 1]),
        "X_val": pd.DataFrame({"feature": [1, 2]}),
        "y_val": pd.Series([0, 1]),
        "features": ["feature"]
    }

    with patch.object(mp.joblib, "dump"):
        result = mp.evaluate_model(
            {"best_model": model, "best_name": "Test", "final_table": None},
            data
        )

    assert result["model_name"] == "Test"
    assert "accuracy" in result
    assert "f1" in result


def test_evaluate_model_missing_data():
    with pytest.raises(KeyError):
        mp.evaluate_model(MagicMock(), {})


# =====================================================
# 5. TESTS save_model()
# =====================================================

def test_save_model_invalid_input():
    with pytest.raises(ValueError):
        mp.save_model("invalid model")


def test_save_model_normal():
    model = MagicMock()

    final_table = pd.DataFrame(
        {"f1": [0.85]},
        index=["Test"]
    )

    results = {
        "best_model": model,
        "best_name": "Test",
        "features": ["feature"],
        "final_table": final_table
    }

    with patch.object(mp.joblib, "dump"), \
         patch.object(mp.os.path, "exists", return_value=False):

        artifact = mp.save_model(results)

    assert artifact["model"] is model
    assert artifact["model_name"] == "Test"
    assert artifact["features"] == ["feature"]


# =====================================================
# 6. TESTS load_model()
# =====================================================

def test_load_model_missing_file():
    with patch.object(mp.os.path, "exists", return_value=False):
        with pytest.raises(FileNotFoundError):
            mp.load_model()


def test_load_model_normal():
    artifact = {
        "model": MagicMock(),
        "model_name": "Test",
        "features": ["feature"],
        "validation_f1": 0.85,
        "test_metrics": {"f1": 0.80}
    }

    with patch.object(mp.os.path, "exists", return_value=True), \
         patch.object(mp.joblib, "load", return_value=artifact):

        result = mp.load_model()

    assert result["model_name"] == "Test"
    assert result["validation_f1"] == 0.85
