# Tests de la quantification (recherche). Aucune donnée MNIST nécessaire.
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "quantification"))
import quantification as qt  # noqa: E402


def modele(seed=0):
    rng = random.Random(seed)
    return {"W1": [[rng.uniform(-.04, .04) for _ in range(784)] for _ in range(100)],
            "b1": [rng.uniform(-1, 1) for _ in range(100)],
            "W2": [[rng.uniform(-.5, .5) for _ in range(100)] for _ in range(10)],
            "b2": [rng.uniform(-1, 1) for _ in range(10)]}


class TestFormules(unittest.TestCase):
    def test_borne_q(self):
        self.assertEqual([qt.borne_q(b) for b in (8, 4, 2)], [127, 7, 1])

    def test_echelle(self):
        self.assertAlmostEqual(qt.echelle([0.3, -0.635, 0.1], 8), 0.635 / 127)
        self.assertEqual(qt.echelle([0.0, 0.0], 4), 1.0)      # tout nul -> s = 1

    def test_arrondi_s_eloigne_de_zero(self):
        self.assertEqual([qt.arrondi(v) for v in (0.5, -0.5, 1.5, -1.5, 2.5, 0.49, -0.49)],
                         [1, -1, 2, -2, 3, 0, 0])

    def test_code_borne(self):
        self.assertEqual(qt.code(10.0, 1.0, 7), 7)            # borné à +Q
        self.assertEqual(qt.code(-10.0, 1.0, 7), -7)

    def test_exemple_a_la_main(self):
        # B=4 -> Q=7 ; poids [0.7, -0.35, 0.1] -> s = 0.1 ; q = [7, -4 (3.5 s'éloigne), 1]
        s = qt.echelle([0.7, -0.35, 0.1], 4)
        self.assertAlmostEqual(s, 0.1)
        self.assertEqual([qt.code(w, s, 7) for w in (0.7, -0.35, 0.1)], [7, -4, 1])


class TestModele(unittest.TestCase):
    def test_biais_inchanges_et_original_intact(self):
        p = modele(); avant = [r[:] for r in p["W1"]]
        for mode in qt.MODES:
            q = qt.quantifier_modele(p, 4, mode)
            self.assertEqual(q["b1"], p["b1"]); self.assertEqual(q["b2"], p["b2"])
        self.assertEqual(p["W1"], avant)

    def test_deux_bits_trois_niveaux(self):
        q = qt.quantifier_modele(modele(), 2, "layer")
        for M in ("W1", "W2"):
            niveaux = {round(w, 12) for r in q[M] for w in r}
            self.assertLessEqual(len(niveaux), 3)             # {-s, 0, +s}

    def test_erreur_d_arrondi_bornee(self):
        p = modele()
        for bits in (8, 4):
            s = qt.echelle([w for r in p["W2"] for w in r], bits)
            q = qt.quantifier_modele(p, bits, "layer")
            ecart = max(abs(a - b) for r1, r2 in zip(p["W2"], q["W2"]) for a, b in zip(r1, r2))
            self.assertLessEqual(ecart, s / 2 + 1e-12)        # |w - w_chapeau| <= s/2

    def test_global_vs_layer(self):
        p = modele()                                          # W2 a de plus grandes valeurs que W1
        g, l = qt.quantifier_modele(p, 4, "global"), qt.quantifier_modele(p, 4, "layer")
        self.assertEqual(g["W2"], l["W2"])                    # W2 porte le max : même échelle
        self.assertNotEqual(g["W1"], l["W1"])                 # W1 est plus finement codée en 'layer'

    def test_mode_inconnu(self):
        with self.assertRaises(ValueError):
            qt.quantifier_modele(modele(), 8, "autre")

    def test_plus_de_bits_plus_precis(self):
        p = modele()
        def err(bits):
            q = qt.quantifier_modele(p, bits, "layer")
            return sum(abs(a - b) for r1, r2 in zip(p["W2"], q["W2"]) for a, b in zip(r1, r2))
        self.assertLess(err(8), err(4)); self.assertLess(err(4), err(2))


if __name__ == "__main__":
    unittest.main()