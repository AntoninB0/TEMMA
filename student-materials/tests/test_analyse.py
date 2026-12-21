# Tests de l'analyse (comparer, tracer, conclure) sur un CSV inventé dont on connaît la réponse.
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "quantification"))
import analyse as an  # noqa: E402


def ligne(seed, bits, mode, c, n_, n=10000):
    return {"seed": seed, "bits": bits, "mode": mode, "clean": c, "noisy": n_, "n": n}


def jeu():
    """FP32 = 90 (propre) / 80 (bruité), pour chaque graine. 8 bits : -0,5 ; 4 bits : -1,0 pile
    (propre) et -2 (bruité) en échelle global, -0,5 en layer ; 2 bits : -30."""
    rows = []
    for s in (42, 43, 44):
        rows.append(ligne(s, 32, "fp32", 90.0, 80.0))
        for m in ("global", "layer"):
            rows.append(ligne(s, 8, m, 89.5, 79.5))
            rows.append(ligne(s, 4, m, 89.0 if m == "global" else 89.5, 78.0 if m == "global" else 79.5))
            rows.append(ligne(s, 2, m, 60.0, 50.0))
    return rows


class TestAnalyse(unittest.TestCase):
    def test_ecart_meme_graine_meme_condition(self):
        rows = jeu()
        rows[0]["clean"] = 95.0                      # seule la graine 42 a une autre référence
        e = [x for x in an.ecarts(rows) if x["seed"] == 42 and x["bits"] == 8
             and x["mode"] == "layer" and x["cond"] == "clean"][0]
        self.assertAlmostEqual(e["ecart"], -5.5)     # 89,5 - 95 ; les autres graines intactes
        e43 = [x for x in an.ecarts(rows) if x["seed"] == 43 and x["bits"] == 8
               and x["mode"] == "layer" and x["cond"] == "clean"][0]
        self.assertAlmostEqual(e43["ecart"], -0.5)

    def test_seuil_inclusif(self):
        # Écart de -1,0 pile : la consigne dit « au moins 1 point » -> franchit
        e = [x for x in an.ecarts(jeu()) if x["bits"] == 4 and x["mode"] == "global" and x["cond"] == "clean"]
        self.assertTrue(all(x["franchit"] for x in e))
        e8 = [x for x in an.ecarts(jeu()) if x["bits"] == 8]
        self.assertFalse(any(x["franchit"] for x in e8))

    def test_premier_niveau(self):
        self.assertEqual(an.premier_niveau(an.ecarts(jeu())), 4)

    def test_aucun_niveau(self):
        rows = [r for r in jeu() if r["bits"] != 2]
        for r in rows:
            if r["bits"] == 4:
                r["clean"], r["noisy"] = 89.9, 79.9
        self.assertIsNone(an.premier_niveau(an.ecarts(rows)))

    def test_non_monotone(self):
        rows = jeu()
        for r in rows:                               # 2 bits meilleur que 4 bits : cas à signaler
            if r["seed"] == 42 and r["bits"] == 2 and r["mode"] == "layer":
                r["clean"] = 95.0
        nm = an.non_monotones(an.ecarts(rows))
        self.assertTrue(any(x[0] == 42 and x[1] == "layer" and x[2] == "clean" for x in nm))

    def test_verifier_refuse_sans_reference(self):
        with self.assertRaises(ValueError):
            an.verifier([r for r in jeu() if not (r["seed"] == 44 and r["bits"] == 32)])

    def test_verifier_refuse_n_different(self):
        rows = jeu(); rows[3]["n"] = 200
        with self.assertRaises(ValueError):
            an.verifier(rows)

    def test_nombre_de_cas(self):
        self.assertEqual(len(an.ecarts(jeu())), 3 * 3 * 2 * 2)    # graines x bits x échelles x conditions

    def test_constats_texte(self):
        texte, _ = an.constats(jeu())
        self.assertIn("Premier niveau testé qui franchit le seuil : 4 bits", texte)
        self.assertIn("4 bits : 6/12", texte)                     # échelle global seulement : 3 graines x 2 conditions

    def test_figure_et_csv(self):
        with tempfile.TemporaryDirectory() as d:
            an.tracer(jeu(), Path(d) / "f.png")
            an.ecrire_ecarts(an.ecarts(jeu()), Path(d) / "e.csv")
            self.assertGreater((Path(d) / "f.png").stat().st_size, 1000)
            self.assertEqual(len((Path(d) / "e.csv").read_text().splitlines()), 1 + 36)


if __name__ == "__main__":
    unittest.main()