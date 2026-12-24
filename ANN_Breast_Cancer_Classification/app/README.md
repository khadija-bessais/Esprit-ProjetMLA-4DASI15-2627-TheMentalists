# Application Flask

Interface web du modèle ANN produit par le notebook. Outil pédagogique, pas un dispositif médical.

Depuis ce dossier :

```
pip install -r requirements.txt
python app.py
```

Puis ouvrir http://127.0.0.1:5000

- **Un patient** : formulaire de 30 mesures, avec les raisons du résultat
- **Fichier CSV** : plusieurs patients à la fois
- **Journal** : date, résultat et version du modèle pour chaque analyse, sans les mesures. Il est stocké dans `logs/predictions.csv`, qui n'est pas versionné.
- **Le modèle** : performances, seuils et vue 3D du réseau, dessinée avec ses vrais poids
- **Pipeline** : étapes du pipeline MLOps, lien vers son code et commandes pour le démarrer
- **Animations** : l'ADN de l'accueil, les particules et le journal en 3D utilisent Three.js 0.188 (licence MIT), fourni dans `static/vendor` : l'application marche sans internet
- **API** : `POST /api/predict` avec un objet JSON contenant les 30 mesures

Tests : `python -m unittest discover tests`

Le modèle est lu dans `../models`. Pour le régénérer, exécuter le notebook en entier. Il faut garder la même version de scikit-learn pour l'entraînement et pour l'application.
