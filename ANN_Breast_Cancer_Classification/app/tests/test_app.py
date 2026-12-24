"""Lancer depuis le dossier app : python -m unittest discover tests"""
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import create_app  # noqa: E402
import json  # noqa: E402

META = json.loads((Path(__file__).resolve().parents[2] / "models" / "metadata.json").read_text(encoding="utf-8"))
EXAMPLES = {k: e["values"] for k, e in META["examples"].items()}


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.log = Path(cls.folder.name) / "journal.csv"
        cls.client = create_app(log_path=cls.log).test_client()

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def upload(self, text):
        return self.client.post("/lot", data={"fichier": (io.BytesIO(text.encode()), "p.csv")})

    def test_pages(self):
        for url in ["/", "/lot", "/modele", "/journal", "/pipeline", "/?exemple=benign"]:
            self.assertEqual(self.client.get(url).status_code, 200, url)
        self.assertEqual(self.client.get("/?exemple=inconnu").status_code, 404)

    def test_pipeline_page_gives_link_and_commands(self):
        text = self.client.get("/pipeline").text
        self.assertIn("/mlops_pipeline\"", text)
        self.assertIn("main.py --step all", text)
        self.assertIn(r"cd C:\projets\pipeline\mlops_pipeline", text)

    def test_network_view_uses_the_real_weights(self):
        text = self.client.get("/modele").text
        data = json.loads(text.split('id="network-data">')[1].split("</script>")[0])
        self.assertEqual((len(data["labels"]), len(data["paths"]), len(data["paths"][0])), (30, 30, len(data["outputs"])))

    def test_examples_fall_in_their_zone(self):
        for zone, values in EXAMPLES.items():
            r = self.client.post("/api/predict", json=values)
            self.assertEqual((r.status_code, r.json["zone"]), (200, zone))
            self.assertEqual(r.json["warnings"], [])

    def test_form_matches_api_and_accepts_decimal_comma(self):
        values = {k: str(v).replace(".", ",") for k, v in EXAMPLES["malignant"].items()}
        r = self.client.post("/", data=values)
        self.assertEqual(r.status_code, 200)
        self.assertIn("Probablement malin", r.text)

    def test_invalid_values_are_rejected(self):
        for bad in ["", "abc", "-1", "nan", "inf"]:
            values = {**EXAMPLES["benign"], "radius1": bad}
            self.assertEqual(self.client.post("/", data=values).status_code, 400, bad)
            r = self.client.post("/api/predict", json=values)
            self.assertEqual((r.status_code, list(r.json["errors"])), (400, ["radius1"]), bad)
        self.assertEqual(self.client.post("/api/predict", data="x").status_code, 400)

    def test_out_of_range_gives_a_warning(self):
        r = self.client.post("/api/predict", json={**EXAMPLES["benign"], "radius1": 500})
        self.assertEqual(len(r.json["warnings"]), 1)

    def test_explanation_adds_up_to_the_probability(self):
        for zone, values in EXAMPLES.items():
            r = self.client.post("/api/predict", json=values).json
            e = r["explanation"]
            total = e["reference"] + sum(x["contribution"] for x in e["reasons"]) + e["others"]
            self.assertAlmostEqual(total, r["probability"], places=6)
            sizes = [abs(x["contribution"]) for x in e["reasons"]]
            self.assertEqual(sizes, sorted(sizes, reverse=True))
            again = self.client.post("/api/predict", json=values).json
            self.assertEqual(again["explanation"], e)
        self.assertIn("Pourquoi ce résultat", self.client.post("/", data=EXAMPLES["benign"]).text)

    def test_log_records_results_without_measurements(self):
        before = len(self.log.read_text(encoding="utf-8").splitlines()) if self.log.exists() else 1
        self.client.post("/", data=EXAMPLES["malignant"])
        self.upload(self.client.get("/exemple.csv").text)
        self.client.post("/", data={"radius1": "abc"})
        lines = self.log.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines) - before, 4)
        self.assertEqual(lines[0], "date,source,model,probability,zone,out_of_range")
        self.assertIn(META["model_sha256"][:12], self.client.get("/journal").text)

    def test_batch(self):
        text = self.client.get("/exemple.csv").text
        r = self.upload(text)
        self.assertEqual(r.status_code, 200)
        self.assertIn("3 ligne(s) lue(s)", r.text)
        semicolon = text.replace(",", ";").replace(".", ",")
        self.assertIn("3 ligne(s) lue(s)", self.upload(semicolon).text)
        broken = text + "x" + text.splitlines()[1][5:] + "\n"
        self.assertIn("ligne(s) invalide(s)", self.upload(broken).text)

    def test_batch_errors(self):
        header = self.client.get("/exemple.csv").text.splitlines()[0]
        for text in ["", "a,b\n1,2\n", header + "\n"]:
            self.assertEqual(self.upload(text).status_code, 400, text)
        self.assertEqual(self.client.post("/lot").status_code, 400)
        self.assertEqual(self.upload("a" * (3 * 1024 * 1024)).status_code, 413)


if __name__ == "__main__":
    unittest.main()
