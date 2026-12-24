"""Pipeline MLOps (Breast Cancer WDBC) : Data Understanding, Modeling et Evaluation."""
import hashlib
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # génère les images sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "wdbc.csv"
REPORTS_DIR = "reports"
ARTIFACTS_DIR = "artifacts"
SEED = 42

PARAM_GRID = {
    "ann__hidden_layer_sizes": [(5,), (15,), (30,)],
    "ann__alpha": [0.1, 1, 5, 10],
}
# Un modèle sous ces seuils est refusé
QUALITY_GATE = {"accuracy": 0.93, "recall": 0.88}


def load_data(path=DATA_PATH):
    """Charge le CSV ; le télécharge depuis UCI s'il n'existe pas (cellule 2.3)."""
    if not os.path.exists(path):
        from ucimlrepo import fetch_ucirepo
        ds = fetch_ucirepo(id=17)
        df = pd.concat([ds.data.features, ds.data.targets], axis=1)
        df.to_csv(path, index=False)
        print(f"Données téléchargées et sauvegardées dans {path}")
    return pd.read_csv(path)


def check_data_quality(df):
    """Vérifie dimensions, types, manquants, doublons, répartition M/B (cellules 2.5.1 à 2.5.4)."""
    report = {
        "n_samples": df.shape[0],
        "n_columns": df.shape[1],
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicates": int(df.duplicated().sum()),
        "class_counts": df["Diagnosis"].value_counts().to_dict(),
    }
    for key, value in report.items():
        print(f"{key:14s}: {value}")
    return report


def explore_data(df, reports_dir=REPORTS_DIR):
    """Statistiques, moyennes par classe, corrélations et PCA (cellules 2.5.5, 2.5.6, 2.6).

    Sauvegarde 2 graphiques dans le dossier reports/.
    """
    os.makedirs(reports_dir, exist_ok=True)
    print(df.describe().T.head(10))

    # Moyennes par classe : ratio Malignant / Benign (cellule 2.6)
    class_means = df.groupby("Diagnosis").mean().T
    class_means["Ratio M/B"] = class_means["M"] / class_means["B"]
    top10 = class_means.sort_values("Ratio M/B", ascending=False).head(10).round(2)
    print("\nTop 10 des features les plus discriminantes :\n", top10)

    # Matrice de corrélation
    numeric_df = df.select_dtypes(include="number")
    plt.figure(figsize=(15, 15))
    sns.heatmap(numeric_df.corr(), cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "correlation_matrix.png"))
    plt.close()

    # Variance expliquée par la PCA
    X_scaled = StandardScaler().fit_transform(numeric_df)
    pca = PCA().fit(X_scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_) * 100
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
    plt.axhline(80, linestyle="--", label="80 %")
    plt.xlabel("Composante principale")
    plt.ylabel("Variance cumulée (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(reports_dir, "pca_variance.png"))
    plt.close()
    print(f"\nGraphiques sauvegardés dans {reports_dir}/")
    return top10


def prepare_data(df):
    """Nettoie, encode la cible (M=1, B=0) et standardise les features.

    Retourne: X_scaled (DataFrame), y (Series), scaler
    """
    df = df.drop_duplicates().dropna()
    X = df.drop(columns="Diagnosis")
    y = (df["Diagnosis"] == "M").astype(int)
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)
    return X_scaled, y, scaler


# --------------------------------------------------------------------------
# Modeling
# --------------------------------------------------------------------------
def split_data(df, test_size=0.2):
    """Nettoie, encode la cible (M=1, B=0) et sépare train / test (stratifié).

    Les features ne sont pas standardisées ici : le scaler fait partie du modèle et
    n'apprend que sur le train. prepare_data() utilise toutes les données, donc
    l'employer avant la séparation ferait fuiter le test dans l'entraînement.
    """
    df = df.drop_duplicates().dropna()
    X = df.drop(columns="Diagnosis")
    y = (df["Diagnosis"] == "M").astype(int)
    return train_test_split(X, y, test_size=test_size, random_state=SEED, stratify=y)


def escalation_thresholds(y_true, proba, target=0.99):
    """Seuils de la zone incertaine : bas = sensibilité >= target, haut = spécificité >= target."""
    y_true = np.asarray(y_true)
    malignant, benign = np.sort(proba[y_true == 1]), np.sort(proba[y_true == 0])
    low = malignant[int(np.floor((1 - target) * len(malignant) + 1e-9))]
    high = np.nextafter(benign[-1 - int(np.floor((1 - target) * len(benign) + 1e-9))], 1)
    return {"low": float(min(low, high)), "high": float(max(low, high))}


def train_model(X_train, y_train, param_grid=None):
    """Entraîne l'ANN (tanh, L-BFGS, L2) avec recherche d'hyperparamètres.

    Retourne: modèle (scaler + ANN), infos (hyperparamètres, score CV, seuils)
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ann", MLPClassifier(activation="tanh", solver="lbfgs", max_iter=500, random_state=SEED)),
    ])
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipeline, param_grid or PARAM_GRID, scoring="neg_log_loss", cv=cv)
    search.fit(X_train, y_train)
    # Seuils calculés sur des prédictions hors échantillon du train, jamais sur le test
    oof = cross_val_predict(search.best_estimator_, X_train, y_train, cv=cv,
                            method="predict_proba")[:, 1]
    info = {
        "best_params": {k.replace("ann__", ""): v for k, v in search.best_params_.items()},
        "cv_log_loss": float(-search.best_score_),
        "thresholds": escalation_thresholds(y_train, oof),
    }
    return search.best_estimator_, info


def evaluate_model(model, X_test, y_test, thresholds, reports_dir=REPORTS_DIR):
    """Mesure les performances sur le test. Sauvegarde metrics.json et la matrice de confusion."""
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    y_test = np.asarray(y_test)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "missed_cancers": int(((pred == 0) & (y_test == 1)).sum()),
        "missed_cancers_with_zone": int(((proba < thresholds["low"]) & (y_test == 1)).sum()),
        "escalated_share": ((proba >= thresholds["low"]) & (proba < thresholds["high"])).mean(),
    }
    metrics = {k: v if isinstance(v, int) else round(float(v), 4) for k, v in metrics.items()}

    os.makedirs(reports_dir, exist_ok=True)
    with open(os.path.join(reports_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    display = ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Bénin", "Malin"], cmap="Blues", colorbar=False)
    display.ax_.set(xlabel="Prédiction", ylabel="Diagnostic réel")
    display.figure_.tight_layout()
    display.figure_.savefig(os.path.join(reports_dir, "confusion_matrix.png"))
    plt.close(display.figure_)
    return metrics


def check_quality_gate(metrics, gate=None):
    """Retourne la liste des critères non respectés (vide si le modèle est accepté)."""
    return [f"{name} = {metrics[name]:.4f} (minimum {minimum})"
            for name, minimum in (gate or QUALITY_GATE).items() if metrics[name] < minimum]


def file_sha256(path):
    """Empreinte d'un fichier, pour relier un modèle à ses données."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def save_model(model, metadata, artifacts_dir=ARTIFACTS_DIR):
    """Sauvegarde le modèle et ses métadonnées, avec l'empreinte du modèle."""
    os.makedirs(artifacts_dir, exist_ok=True)
    model_path = os.path.join(artifacts_dir, "model.joblib")
    joblib.dump(model, model_path)
    metadata = {**metadata, "model_sha256": file_sha256(model_path)}
    with open(os.path.join(artifacts_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata


def load_model(artifacts_dir=ARTIFACTS_DIR):
    """Charge le modèle et ses métadonnées. Refuse un modèle qui ne correspond pas à sa fiche."""
    model_path = os.path.join(artifacts_dir, "model.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"{model_path} introuvable : lancez d'abord --step train")
    with open(os.path.join(artifacts_dir, "metadata.json"), encoding="utf-8") as f:
        metadata = json.load(f)
    if file_sha256(model_path) != metadata["model_sha256"]:
        raise ValueError("Le modèle ne correspond pas à metadata.json : relancez --step train")
    return joblib.load(model_path), metadata
