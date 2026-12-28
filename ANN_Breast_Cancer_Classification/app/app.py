"""Application Flask : aide au classement des tumeurs du sein (modèle ANN du notebook)."""
import csv
import hashlib
import io
import json
import math
import mimetypes
import threading
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, Response, abort, jsonify, render_template, request

from explain import ShapleyExplainer

# Certains PC Windows déclarent les .js en « text/plain » : le navigateur bloque alors les animations
mimetypes.add_type("text/javascript", ".js")

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
LOG_PATH = Path(__file__).resolve().parent / "logs" / "predictions.csv"
LOG_FIELDS = ["date", "source", "model", "probability", "zone", "out_of_range"]
MAX_ROWS = 1000
TOP_REASONS = 6
LOG_ROWS_SHOWN = 100

MEASURES = [
    ("radius", "Rayon"),
    ("texture", "Texture"),
    ("perimeter", "Périmètre"),
    ("area", "Aire"),
    ("smoothness", "Irrégularité du contour"),
    ("compactness", "Compacité"),
    ("concavity", "Concavité"),
    ("concave_points", "Points concaves"),
    ("symmetry", "Symétrie"),
    ("fractal_dimension", "Dimension fractale"),
]
GROUPS = [("1", "Moyenne"), ("2", "Erreur standard"), ("3", "Valeur extrême")]
LABELS = {m + g: f"{ml} ({gl.lower()})" for m, ml in MEASURES for g, gl in GROUPS}

REPOSITORY = "https://github.com/khadija-bessais/Esprit-ProjetMLA-4DASI15-2627-TheMentalists"
PIPELINE_BRANCH = "feature/mlops-pipeline"   # mettre "main" une fois la branche fusionnée
PIPELINE = {"url": f"{REPOSITORY}/tree/{PIPELINE_BRANCH}/mlops_pipeline"}
PIPELINE_STEPS = [   # titre, description, dessin de l'icône
    ("Données", "569 patients, UCI", '<ellipse cx="12" cy="6" rx="7" ry="3"/><path d="M5 6v12c0 1.7 3.1 3 7 3s7-1.3 7-3V6M5 12c0 1.7 3.1 3 7 3s7-1.3 7-3"/>'),
    ("Contrôle", "Format et valeurs", '<circle cx="11" cy="11" r="6"/><path d="m16 16 4 4M8.5 11l2 2 3.5-4"/>'),
    ("Entraînement", "Réseau de neurones", '<circle cx="5" cy="7" r="2"/><circle cx="5" cy="17" r="2"/><circle cx="19" cy="12" r="2"/><path d="m7 8 10 3.4M7 16l10-3.4"/>'),
    ("Évaluation", "114 patients de test", '<path d="M4 20h16M7 16v-5M12 16V5M17 16V9"/>'),
    ("Qualité", "Accepté ou refusé", '<path d="M12 3 5 6v5c0 5 3 8 7 10 4-2 7-5 7-10V6z"/><path d="m9 12 2 2 4-4"/>'),
    ("API", "FastAPI et Docker", '<path d="m9 8-4 4 4 4M15 8l4 4-4 4"/>'),
]
PIPELINE_START = [   # titre, remarque, commandes
    ("Télécharger le projet", "À faire une seule fois.",
     [f"git clone -b {PIPELINE_BRANCH} {REPOSITORY}.git C:\\projets\\pipeline", "cd C:\\projets\\pipeline\\mlops_pipeline"]),
    ("Installer", "À faire une seule fois. L'installation peut prendre plusieurs minutes.",
     ["python -m venv venv", "venv\\Scripts\\python -m pip install -r requirements-dev.txt"]),
    ("Lancer le pipeline complet", "Le résultat attendu à la fin : modèle accepté.",
     ["venv\\Scripts\\python main.py --step all"]),
    ("Ouvrir l'API", 'Puis aller sur <a href="http://127.0.0.1:8000/docs" target="_blank" rel="noopener">127.0.0.1:8000/docs</a>. Ce lien marche seulement quand l\'API est lancée. Ctrl + C pour arrêter.',
     ["venv\\Scripts\\python -m uvicorn app:app --port 8000"]),
    ("Voir l'historique des entraînements", 'Arrêter d\'abord l\'API avec Ctrl + C, lancer la commande, puis aller sur <a href="http://127.0.0.1:5001" target="_blank" rel="noopener">127.0.0.1:5001</a> (MLflow). Ce lien marche seulement quand MLflow est lancé.',
     ["venv\\Scripts\\python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001"]),
]

ZONES = {
    "benign": {"title": "Probablement bénin", "text": "La probabilité est sous le seuil bas."},
    "uncertain": {"title": "Cas incertain", "text": "La probabilité est entre les deux seuils : avis d'un clinicien nécessaire."},
    "malignant": {"title": "Probablement malin", "text": "La probabilité atteint ou dépasse le seuil haut."},
}


def parse_values(raw, features):
    """Convertit les valeurs saisies. Retourne (valeurs, erreurs, avertissements)."""
    values, errors, warnings = {}, {}, []
    for feature in features:
        name = feature["name"]
        text = str(raw.get(name, "") if raw.get(name) is not None else "").strip().replace(",", ".")
        if not text:
            errors[name] = "Valeur manquante"
            continue
        try:
            value = float(text)
        except ValueError:
            errors[name] = "Nombre invalide"
            continue
        if not math.isfinite(value) or value < 0:
            errors[name] = "Doit être un nombre positif ou nul"
            continue
        values[name] = value
        if not feature["min"] <= value <= feature["max"]:
            warnings.append(
                f"{LABELS[name]} : {value:g} est hors de la plage d'entraînement "
                f"({feature['min']:g} à {feature['max']:g})."
            )
    return values, errors, warnings


class PredictionLog:
    """Journal d'audit : date, résultat et version du modèle, jamais les mesures du patient."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def add(self, source, model, entries):
        now = datetime.now().isoformat(timespec="seconds")
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            is_new = not self.path.exists()
            with self.path.open("a", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                if is_new:
                    writer.writerow(LOG_FIELDS)
                for result, warnings in entries:
                    writer.writerow([now, source, model, f"{result['probability']:.4f}", result["zone"], len(warnings)])

    def last(self, count):
        """Retourne (dernières entrées, de la plus récente à la plus ancienne ; nombre total)."""
        with self.lock:
            if not self.path.exists():
                return [], 0
            with self.path.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        return rows[::-1][:count], len(rows)


def create_app(log_path=LOG_PATH):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024

    model_path = MODEL_DIR / "breast_cancer_ann.joblib"
    meta = json.loads((MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != meta["model_sha256"]:
        raise RuntimeError("Le modèle ne correspond pas à metadata.json : réexécutez le notebook.")
    model = joblib.load(model_path)
    version = meta["model_sha256"][:12]
    features = meta["features"]
    names = [f["name"] for f in features]
    low, high = meta["thresholds"]["low"], meta["thresholds"]["high"]
    explainer = ShapleyExplainer(model, pd.read_csv(MODEL_DIR / "background.csv")[names])
    log = PredictionLog(log_path)

    # Poids réels du réseau pour la vue 3D ; un poids positif pousse vers « malin »
    to_hidden, to_output = model.named_steps["ann"].coefs_
    order = [names.index(m + g) for g, _ in GROUPS for m, _ in MEASURES]
    network = {
        "labels": [LABELS[names[i]] for i in order],
        "paths": (to_hidden * to_output.ravel())[order].round(4).tolist(),
        "outputs": to_output.ravel().round(4).tolist(),
    }

    def predict(rows):
        probabilities = model.predict_proba(pd.DataFrame(rows, columns=names))[:, 1]
        results = []
        for p in probabilities:
            zone = "benign" if p < low else "malignant" if p >= high else "uncertain"
            results.append({"probability": float(p), "zone": zone, "label": ZONES[zone]["title"]})
        return results

    def explain(values):
        contributions = explainer.explain(values)
        ranked = sorted(contributions, key=lambda n: -abs(contributions[n]))
        reasons = [{"name": n, "label": LABELS[n], "value": values[n], "contribution": contributions[n]}
                   for n in ranked[:TOP_REASONS]]
        return {
            "reference": explainer.reference,
            "reasons": reasons,
            "others": sum(contributions[n] for n in ranked[TOP_REASONS:]),
            "scale": max(abs(r["contribution"]) for r in reasons) or 1,
        }

    @app.template_filter("points")
    def points(value):
        return f"{value * 100:+.1f}".replace(".", ",").replace("-", "\u2212")

    @app.template_filter("pct")
    def pct(value):
        return f"{value * 100:.1f}".replace(".", ",") + "\u00a0%"

    @app.context_processor
    def shared():
        return {"meta": meta, "low": low, "high": high, "zones": ZONES, "version": version}

    def page(status=200, **context):
        defaults = {
            "measures": MEASURES, "groups": GROUPS, "labels": LABELS,
            "ranges": {f["name"]: f for f in features},
            "form": {}, "errors": {}, "warnings": [], "result": None, "example": None, "explanation": None,
        }
        return render_template("index.html", **{**defaults, **context}), status

    @app.get("/")
    def index():
        key = request.args.get("exemple")
        example = meta["examples"].get(key)
        if key and example is None:
            abort(404)
        return page(form=example["values"] if example else {}, example=example)

    @app.post("/")
    def predict_form():
        form = {name: request.form.get(name, "") for name in names}
        values, errors, warnings = parse_values(form, features)
        if errors:
            return page(400, form=form, errors=errors)
        result = predict([values])[0]
        log.add("formulaire", version, [(result, warnings)])
        return page(form=form, warnings=warnings, result=result, explanation=explain(values))

    @app.route("/lot", methods=["GET", "POST"])
    def batch():
        if request.method == "GET":
            return render_template("batch.html", rows=None, error=None)

        def fail(message):
            return render_template("batch.html", rows=None, error=message), 400

        upload = request.files.get("fichier")
        if not upload or not upload.filename:
            return fail("Choisissez un fichier CSV.")
        try:
            text = upload.read().decode("utf-8-sig")
        except UnicodeDecodeError:
            return fail("Le fichier doit être un CSV encodé en UTF-8.")
        header = text.split("\n", 1)[0]
        reader = csv.DictReader(io.StringIO(text), delimiter=";" if ";" in header else ",")
        reader.fieldnames = [(c or "").strip() for c in reader.fieldnames or []]
        missing = [n for n in names if n not in reader.fieldnames]
        if missing:
            return fail("Colonnes manquantes : " + ", ".join(missing))
        try:
            records = list(reader)
        except csv.Error:
            return fail("Le fichier CSV est illisible.")
        if not records:
            return fail("Le fichier ne contient aucune ligne de données.")
        if len(records) > MAX_ROWS:
            return fail(f"Le fichier dépasse {MAX_ROWS} lignes.")

        rows, valid = [], []
        for number, record in enumerate(records, start=1):
            values, errors, warnings = parse_values(record, features)
            row = {"number": number, "warnings": len(warnings), "result": None,
                   "error": "; ".join(f"{n} : {e.lower()}" for n, e in errors.items())}
            rows.append(row)
            if not errors:
                valid.append((row, values, warnings))
        if valid:
            for (row, _, _), result in zip(valid, predict([v for _, v, _ in valid])):
                row["result"] = result
            log.add("csv", version, [(row["result"], warnings) for row, _, warnings in valid])
        counts = {z: sum(1 for r in rows if r["result"] and r["result"]["zone"] == z) for z in ZONES}
        return render_template("batch.html", rows=rows, error=None, counts=counts,
                               invalid=len(rows) - len(valid))

    @app.get("/exemple.csv")
    def example_csv():
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=names, lineterminator="\n")
        writer.writeheader()
        writer.writerows(e["values"] for e in meta["examples"].values())
        return Response(out.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=exemple.csv"})

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Le corps doit être un objet JSON contenant les 30 mesures."), 400
        values, errors, warnings = parse_values(payload, features)
        if errors:
            return jsonify(errors=errors), 400
        result = predict([values])[0]
        log.add("api", version, [(result, warnings)])
        explanation = explain(values)
        return jsonify(**result, thresholds=meta["thresholds"], warnings=warnings, model=version,
                       explanation={k: explanation[k] for k in ("reference", "reasons", "others")})

    @app.get("/journal")
    def journal():
        rows, total = log.last(LOG_ROWS_SHOWN)
        return render_template("journal.html", rows=rows, total=total)

    @app.get("/modele")
    def about():
        return render_template("model.html", network=network)

    @app.get("/pipeline")
    def pipeline():
        return render_template("pipeline.html", pipeline=PIPELINE, steps=PIPELINE_STEPS, start=PIPELINE_START)

    @app.errorhandler(413)
    def too_large(_):
        return render_template("batch.html", rows=None, error="Le fichier dépasse 2 Mo."), 413

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000)
