"""Explication d'une prédiction par valeurs de Shapley, estimées par permutations."""
import numpy as np
import pandas as pd


class ShapleyExplainer:
    """Répartit l'écart entre la probabilité d'un patient et la probabilité moyenne de référence.

    Pour chaque ordre tiré au hasard, les mesures des patients de référence sont remplacées une à une
    par celles du patient. Le changement moyen de probabilité est la contribution de la mesure.
    La somme des contributions est donc toujours égale à (probabilité - référence).
    """

    def __init__(self, model, background, n_orders=20, seed=42):
        self.model = model
        self.names = list(background.columns)
        self.background = background.to_numpy(dtype=float)
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(len(self.names)) for _ in range(n_orders)]
        # chaque ordre est aussi parcouru à l'envers, ce qui réduit la variance
        self.orders = orders + [order[::-1] for order in orders]
        self.reference = float(self._proba(self.background).mean())

    def _proba(self, rows):
        return self.model.predict_proba(pd.DataFrame(rows, columns=self.names))[:, 1]

    def explain(self, values):
        """`values` : dictionnaire {mesure: valeur}. Retourne {mesure: contribution}."""
        x = np.array([values[n] for n in self.names], dtype=float)
        n_rows, n_features = self.background.shape
        blocks = []
        for order in self.orders:
            current = self.background.copy()
            blocks.append(current.copy())
            for j in order:
                current[:, j] = x[j]
                blocks.append(current.copy())
        steps = self._proba(np.concatenate(blocks)).reshape(len(self.orders), n_features + 1, n_rows).mean(axis=2)
        total = np.zeros(n_features)
        for order, step in zip(self.orders, steps):
            total[order] += np.diff(step)
        return dict(zip(self.names, (total / len(self.orders)).tolist()))
