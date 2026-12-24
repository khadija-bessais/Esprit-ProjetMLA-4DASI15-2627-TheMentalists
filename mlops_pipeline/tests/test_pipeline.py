import json

import numpy as np
import pytest

from model_pipeline import (check_data_quality, check_quality_gate, evaluate_model,
                            load_model, prepare_data)


def test_data_quality(df):
    report = check_data_quality(df)
    assert (report["n_samples"], report["n_missing"], report["n_duplicates"]) == (569, 0, 0)
    assert report["class_counts"] == {"B": 357, "M": 212}


def test_prepare_data_standardizes(df):
    X, y, _ = prepare_data(df)
    assert np.allclose(X.mean(), 0) and np.allclose(X.std(ddof=0), 1)
    assert set(y) == {0, 1}


def test_split_is_disjoint_and_stratified(split):
    X_train, X_test, y_train, y_test = split
    assert not set(X_train.index) & set(X_test.index)
    assert len(X_train) + len(X_test) == 569
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_scaler_learns_from_train_only(trained, split):
    assert np.allclose(trained[0].named_steps["scaler"].mean_, split[0].mean())


def test_model_passes_quality_gate(trained, split, tmp_path):
    model, info = trained
    assert 0 <= info["thresholds"]["low"] <= info["thresholds"]["high"] <= 1
    metrics = evaluate_model(model, split[1], split[3], info["thresholds"], tmp_path)
    assert check_quality_gate(metrics) == []
    assert json.loads((tmp_path / "metrics.json").read_text()) == metrics
    assert (tmp_path / "confusion_matrix.png").exists()


def test_quality_gate_rejects_a_weak_model():
    failures = check_quality_gate({"accuracy": 0.95, "recall": 0.5})
    assert len(failures) == 1 and failures[0].startswith("recall")


def test_saved_model_gives_same_predictions(trained, split, artifacts):
    loaded, _ = load_model(artifacts)
    assert np.array_equal(loaded.predict_proba(split[1]), trained[0].predict_proba(split[1]))


def test_modified_model_is_refused(artifacts, tmp_path):
    for name in ("model.joblib", "metadata.json"):
        (tmp_path / name).write_bytes((artifacts / name).read_bytes())
    with open(tmp_path / "model.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        load_model(tmp_path)


def test_missing_model_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="--step train"):
        load_model(tmp_path)
