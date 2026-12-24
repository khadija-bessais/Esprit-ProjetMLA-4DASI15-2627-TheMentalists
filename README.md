# Classification du cancer du sein par réseau de neurones

Projet de Machine Learning Avancé, Esprit, classe 4DASI15 (2026-2027), équipe **TheMentalists**.

**Sommaire :** [Résultats](#résultats) · [Application web](#lancer-lapplication) · [Notebook](#exécuter-le-notebook) · [Pipeline MLOps](#pipeline-mlops--cancer-du-sein-wdbc)

Le projet classe des tumeurs du sein en bénignes ou malignes à partir de 30 mesures de noyaux cellulaires. Il part d'un article de référence, améliore le modèle, explique ses décisions (XAI) et le met à disposition dans une application web Flask.

> **Outil pédagogique.** Il ne remplace pas un diagnostic médical.

## Résultats

Validation croisée stratifiée à 5 plis, répétée 5 fois (25 tests par modèle), sur 569 patients :

| Modèle | Exactitude | Rappel (cancers détectés) | F1 |
|---|---|---|---|
| **ANN amélioré (retenu)** | **97,7 %** | **95,5 %** | **96,8 %** |
| CatBoost | 97,1 % | 95,5 % | 96,1 % |
| LightGBM | 96,8 % | 94,5 % | 95,7 % |
| KNN | 96,8 % | 93,8 % | 95,6 % |
| XGBoost | 96,2 % | 94,5 % | 94,9 % |
| ANN initial (DSO 1) | 67,6 % | 29,1 % | 31,9 % |

- L'ANN amélioré est significativement meilleur que l'ANN initial. Son avance sur les quatre autres modèles n'est pas statistiquement prouvée.
- L'article annonce 98,8 % d'exactitude. Cette valeur est dans l'intervalle de confiance à 95 % de l'ANN amélioré (96,2 % à 99,1 %), mais sa moyenne reste en dessous.

## Démarche

Le notebook suit la méthodologie **TDSP** (Team Data Science Process) :

| Partie | Contenu |
|---|---|
| Compréhension métier et données | Objectifs, exploration, corrélations, ACP |
| DSO 1 | Reproduction de l'ANN de l'article |
| DSO 2 | Prétraitement, comparaison de modèles, validation croisée, ANN amélioré |
| DSO 3 | Analyse des erreurs, seuils de décision et zone d'incertitude |
| DSO 4 | Comparaison statistique, stabilité, causes de l'amélioration |
| Déploiement et conclusion | Export du modèle, bilan, limites |
| XAI | Transparence, interprétabilité, justification, traçabilité, confiance, équité, robustesse |

## Structure

```
ANN_Breast_Cancer_Classification/
├── notebooks/ANN_Breast_Cancer0.ipynb   analyse complète
├── models/                              modèle exporté, métadonnées, patients de référence
└── app/                                 application Flask
    ├── app.py                           routes et journal des analyses
    ├── explain.py                       explication des prédictions (valeurs de Shapley)
    ├── templates/, static/              interface
    └── tests/                           tests automatiques
mlops_pipeline/                          pipeline MLOps : entraînement, MLflow, API, Docker
```

## Lancer l'application

Avec Python 3.10 :

```
git clone https://github.com/khadija-bessais/Esprit-ProjetMLA-4DASI15-2627-TheMentalists.git
cd Esprit-ProjetMLA-4DASI15-2627-TheMentalists/ANN_Breast_Cancer_Classification/app
pip install -r requirements.txt
python app.py
```

Ouvrir ensuite http://127.0.0.1:5000

Sous Windows, si le clonage échoue avec « Filename too long », cloner dans un dossier au chemin court, par exemple `C:\projets`.

L'application permet de :

- analyser un patient et voir les mesures qui expliquent le résultat ;
- analyser plusieurs patients avec un fichier CSV ;
- consulter le journal des analyses, qui n'enregistre pas les mesures des patients ;
- obtenir une prédiction en JSON avec `POST /api/predict`.

Le résultat est « probablement bénin », « incertain » (à soumettre à un clinicien) ou « probablement malin ».

Tests, depuis le dossier `app` :

```
python -m unittest discover tests
```

## Exécuter le notebook

```
pip install jupyter pandas seaborn matplotlib scikit-learn==1.7.2 xgboost lightgbm catboost shap ucimlrepo
jupyter notebook ANN_Breast_Cancer_Classification/notebooks/ANN_Breast_Cancer0.ipynb
```

Le notebook télécharge les données depuis UCI : une connexion internet est nécessaire. Une exécution complète régénère les fichiers de `models/`.

## Limites

- Un seul jeu de données de 569 patients, sans validation sur des données externes.
- L'optimisation Taguchi de l'article n'est pas reproduite : les hyperparamètres viennent d'une recherche par grille.
- Les cancers de petite taille semblent moins bien détectés, mais ils sont trop peu nombreux pour conclure.
- Les données ne contiennent ni l'âge ni l'origine des patients : l'équité démographique n'a pas pu être évaluée.
- Le modèle résiste au bruit de mesure, mais reste vulnérable à des attaques ciblées.

## Équipe

Khadija Bessais, Emna Jbari, Youssef Gomri, Aymen Fkir, Rayen Sayari, Fares Ben Kheder

## Références

- Rahman et al. (2021). *Artificial Neural Network with Taguchi Method for Robust Classification Model to Improve Classification Accuracy of Breast Cancer.*
- Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B (CC BY 4.0)

---

## Pipeline MLOps : cancer du sein (WDBC)

Partie MLOps du projet : de la donnée brute à une API de prédiction, avec suivi des expériences et contrôle de qualité.

```
données UCI → contrôle → exploration → entraînement → évaluation → contrôle de qualité → API / Docker
                                            └──────── MLflow ────────┘
```

### Installation

Avec Python 3.10, depuis la racine du dépôt :

```
cd mlops_pipeline
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
```

Sous Linux ou macOS, l'activation se fait avec `source venv/bin/activate`.

### Commandes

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

### Modèle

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

### API

Lancer l'entraînement une fois, puis l'API, et ouvrir http://127.0.0.1:8000/docs pour l'essayer avec un exemple.

- `GET /health` : état et version du modèle
- `POST /predict` : 30 mesures en JSON, réponse `benign`, `uncertain` ou `malignant` avec la probabilité

### Docker

Le modèle doit être entraîné avant de construire l'image.

```
docker build -t breast-cancer-api .
docker run --rm -p 127.0.0.1:8000:8000 breast-cancer-api
```

### Intégration continue

À chaque push ou pull request qui modifie ce dossier, GitHub Actions vérifie le style et la sécurité, lance les tests, exécute le pipeline complet, construit l'image Docker et teste l'API dans le conteneur.

### Fichiers de `mlops_pipeline`

| Fichier | Rôle |
|---|---|
| `main.py` | Exécution des étapes |
| `model_pipeline.py` | Données, entraînement, évaluation, sauvegarde |
| `tracking.py` | Suivi MLflow |
| `app.py` | API FastAPI |
| `tests/` | Tests du pipeline et de l'API |
| `Dockerfile`, `Makefile`, `.github/workflows/mlops.yml` | Conteneur, commandes, CI |
