import sys
from pathlib import Path

import pytest
from sklearn.datasets import load_breast_cancer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import FEATURES  # noqa: E402
from model_pipeline import save_model, split_data, train_model  # noqa: E402


@pytest.fixture(scope="session")
def df():
    """WDBC fourni par scikit-learn : les tests n'ont pas besoin d'internet."""
    raw = load_breast_cancer(as_frame=True)
    data = raw.data.set_axis(FEATURES, axis=1)
    data["Diagnosis"] = raw.target.map({0: "M", 1: "B"})
    return data


@pytest.fixture(scope="session")
def split(df):
    return split_data(df)


@pytest.fixture(scope="session")
def trained(split):
    grid = {"ann__hidden_layer_sizes": [(15,)], "ann__alpha": [1, 5]}
    return train_model(split[0], split[2], param_grid=grid)


@pytest.fixture(scope="session")
def artifacts(trained, split, tmp_path_factory):
    folder = tmp_path_factory.mktemp("artifacts")
    model, info = trained
    save_model(model, {**info, "features": split[0].columns.tolist()}, folder)
    return folder
