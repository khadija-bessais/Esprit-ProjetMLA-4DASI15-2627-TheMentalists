# Pipeline MLOps : cancer du sein (WDBC)

Partie MLOps du projet : de la donnée brute à une API de prédiction, avec suivi des expériences et contrôle de qualité.

> **Outil pédagogique.** Il ne remplace pas un diagnostic médical.

```
données UCI → contrôle → exploration → entraînement → évaluation → contrôle de qualité → API / Docker
                                            └──────── MLflow ────────┘
```

## Installation

Avec Python 3.10, depuis la racine du dépôt :

```
cd mlops_pipeline
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
```

Sous Linux ou macOS, l'activation se fait avec `source venv/bin/activate`.

## Commandes

Toutes les commandes se lancent depuis le dossier `mlops_pipeline`.

`make` n'est pas installé par défaut sous Windows : utiliser alors la commande Python.

| Étape | Make | Python |
|---|---|---|
| Pipeline complet | `make pipeline` | `python main.py --step all` |
| Entraînement | `make train` | `python main.py --step train` |
| Évaluation | `make evaluate` | `python main.py --step evaluate` |
| Tests | `make test` | `python -m pytest -q` |
| Style du code | `make lint` | `python -m flake8` |
| Sécurité du code | `make security` | `python -m bandit -q main.py model_pipeline.py tracking.py app.py` |
| Interface MLflow | `make mlflow` | `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001` |
| API | `make serve` | `python -m uvicorn app:app --port 8000` |

Autres étapes de `main.py` : `load`, `check`, `explore`, `prepare`. L'option `--no-mlflow` désactive le suivi.

## Modèle

Réseau de neurones à une couche cachée (`tanh`, L-BFGS, régularisation L2), précédé d'une standardisation. La taille de la couche et la régularisation sont choisies par validation croisée sur le train (80 %). Le test (20 %) ne sert qu'à l'évaluation.

| Mesure sur le test (114 patients) | Valeur |
|---|---|
| Exactitude | 98,2 % |
| Rappel (cancers détectés) | 95,2 % |
| Précision | 100 % |
| AUC | 0,997 |

Ces valeurs viennent d'un seul découpage. En validation croisée répétée, le notebook du projet mesure 97,7 % d'exactitude : c'est le chiffre à retenir.

**Contrôle de qualité :** le pipeline s'arrête en erreur si l'exactitude est sous 93 % ou le rappel sous 88 %.

**Traçabilité :** chaque modèle est lié à l'empreinte de ses données, à ses hyperparamètres et à son run MLflow. Un modèle modifié après l'entraînement est refusé au chargement.

## API

Lancer l'entraînement une fois, puis l'API, et ouvrir http://127.0.0.1:8000/docs pour l'essayer avec un exemple.

- `GET /health` : état et version du modèle
- `POST /predict` : 30 mesures en JSON, réponse `benign`, `uncertain` ou `malignant` avec la probabilité

## Docker

Le modèle doit être entraîné avant de construire l'image.

```
docker build -t breast-cancer-api .
docker run --rm -p 127.0.0.1:8000:8000 breast-cancer-api
```

## Intégration continue

À chaque push ou pull request qui modifie ce dossier, GitHub Actions vérifie le style et la sécurité, lance les tests, exécute le pipeline complet, construit l'image Docker et teste l'API dans le conteneur.

## Structure

| Fichier | Rôle |
|---|---|
| `main.py` | Exécution des étapes |
| `model_pipeline.py` | Données, entraînement, évaluation, sauvegarde |
| `tracking.py` | Suivi MLflow |
| `app.py` | API FastAPI |
| `tests/` | Tests du pipeline et de l'API |
| `Dockerfile`, `Makefile`, `../.github/workflows/mlops.yml` | Conteneur, commandes, CI |
