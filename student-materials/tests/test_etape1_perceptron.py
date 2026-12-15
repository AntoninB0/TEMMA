"""Tests de l'ÉTAPE 1 uniquement (perceptron, bruit)."""
import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "perceptron" / "1-Generalisation"))
import perceptron as p1  # noqa: E402


def quiet(func, *args, **kwargs):
    """Appelle func en masquant ses print (ex. l'avertissement de limite d'époques)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return func(*args, **kwargs)


class TestLecture(unittest.TestCase):
    def test_zero_et_un(self):
        x0, d0 = p1.read_pattern(ROOT / "patterns" / "zero.txt")
        x1, d1 = p1.read_pattern(ROOT / "patterns" / "un.txt")
        self.assertEqual((len(x0), d0, sum(x0)), (48, 0, 16))
        self.assertEqual((len(x1), d1, sum(x1)), (48, 1, 9))
        self.assertTrue(set(x0) <= {0, 1} and set(x1) <= {0, 1})

    def test_ordre_des_pixels(self):
        x0, _ = p1.read_pattern(ROOT / "patterns" / "zero.txt")
        self.assertEqual(x0[:6], [0] * 6)            # 1re ligne vide
        self.assertEqual(x0[6:12], [0, 1, 1, 1, 1, 0])   # 2e ligne ".****."

    def _ecrire(self, contenu):
        tmp = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        tmp.write(contenu)
        tmp.close()
        return tmp.name

    def test_fichiers_invalides(self):
        bonne_ligne = "......\n" * 8
        with self.assertRaises(ValueError):                     # 8 lignes au lieu de 9
            p1.read_pattern(self._ecrire(bonne_ligne))
        with self.assertRaises(ValueError):                     # caractère interdit
            p1.read_pattern(self._ecrire("..a...\n" + "......\n" * 7 + "0\n"))
        with self.assertRaises(ValueError):                     # ligne trop courte
            p1.read_pattern(self._ecrire(".....\n" + "......\n" * 7 + "0\n"))
        with self.assertRaises(ValueError):                     # classe 2
            p1.read_pattern(self._ecrire(bonne_ligne + "2\n"))


class TestCalculs(unittest.TestCase):
    """Exemple du sujet : x=[1,0], w=[0.2,-0.1], b=-0.5, d=1, eta=0.01."""
    x, w, b, d = [1, 0], [0.2, -0.1], -0.5, 1

    def test_score(self):
        self.assertAlmostEqual(p1.score(self.x, self.w, self.b), -0.3)

    def test_decision_et_seuil(self):
        self.assertEqual(p1.decision(self.x, self.w, self.b), 0)    # a = -0.3
        self.assertEqual(p1.decision([0], [0.0], 0.0), 1)           # a = 0 -> classe 1

    def test_update_exemple_papier(self):
        w2, b2, e = p1.update(self.x, self.w, self.b, self.d, eta=0.01)
        self.assertEqual(e, 1)
        self.assertAlmostEqual(w2[0], 0.21)
        self.assertAlmostEqual(w2[1], -0.1)      # pixel éteint : inchangé
        self.assertAlmostEqual(b2, -0.49)

    def test_update_ne_modifie_pas_les_entrees(self):
        w, b = list(self.w), self.b
        p1.update(self.x, w, b, self.d)
        self.assertEqual(w, self.w)
        self.assertEqual(b, self.b)

    def test_pas_de_correction_si_bonne_prediction(self):
        # d=0 et ŷ=0 : e=0, rien ne bouge
        w2, b2, e = p1.update(self.x, self.w, self.b, 0)
        self.assertEqual((w2, b2, e), (self.w, self.b, 0))

    def test_update_sur_48_pixels(self):
        x = [0] * 48
        x[3] = x[10] = 1
        w2, b2, e = p1.update(x, [0.0] * 48, -0.5, 1, eta=0.01)
        self.assertEqual(e, 1)
        for j in range(48):
            self.assertAlmostEqual(w2[j], 0.01 if j in (3, 10) else 0.0)
        self.assertAlmostEqual(b2, -0.49)

    def test_learning_stage_identique_a_update(self):
        x0, d0 = p1.read_pattern(ROOT / "patterns" / "un.txt")
        w = p1.init_params()
        w_copy = list(w)
        w2, b2, e = p1.update(x0, w, p1.BIAS, d0)
        w3, b3, a, y, e3 = p1.learning_stage(x0, d0, w, p1.BIAS, p1.ETA)
        self.assertEqual((w2, b2, e), (w3, b3, e3))
        self.assertEqual(w, w_copy)                      # pas de modification en place
        self.assertAlmostEqual(a, p1.score(x0, w, p1.BIAS))
        self.assertEqual(y, p1.decision(x0, w, p1.BIAS))

    def test_init_params(self):
        w = p1.init_params(42)
        self.assertEqual(len(w), 48)
        self.assertTrue(all(-0.1 <= v <= 0.1 for v in w))
        self.assertEqual(w, p1.init_params(42))          # reproductible
        self.assertNotEqual(w, p1.init_params(43))


class TestEntrainement(unittest.TestCase):
    def setUp(self):
        self.examples = p1.load_examples(ROOT / "patterns")
        self.w0 = p1.init_params()

    def test_converge_a_zero_erreur(self):
        w, b, hist, epochs, ok = p1.train(self.examples, self.w0, p1.BIAS)
        self.assertTrue(ok)
        self.assertGreaterEqual(hist[0], 1)              # au départ, il reste des erreurs
        self.assertEqual(hist[-1], 0)
        self.assertEqual(len(hist), epochs + 1)
        self.assertLess(epochs, p1.MAX_EPOCHS)
        self.assertEqual(p1.count_errors(self.examples, w, b), 0)

    def test_poids_initiaux_intacts(self):
        copie = list(self.w0)
        p1.train(self.examples, self.w0, p1.BIAS)
        self.assertEqual(self.w0, copie)

    def test_reproductible(self):
        r1 = p1.train(self.examples, self.w0, p1.BIAS)
        r2 = p1.train(self.examples, self.w0, p1.BIAS)
        self.assertEqual(r1, r2)

    def test_limite_d_epoques(self):
        w, b, hist, epochs, ok = quiet(p1.train, self.examples, self.w0, p1.BIAS,
                                       max_epochs=0)
        self.assertFalse(ok)
        self.assertEqual(epochs, 0)
        self.assertEqual(w, self.w0)


class TestBruit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "noise.csv").exists():
            raise unittest.SkipTest("noise.csv introuvable")
        cls.examples = p1.load_examples(ROOT / "patterns")
        cls.noise = p1.load_noise(ROOT / "noise.csv")
        cls.w, cls.b, *_ = p1.train(cls.examples, p1.init_params(), p1.BIAS)

    def test_50_copies_par_chiffre_et_par_p(self):
        for d in (0, 1):
            for p in p1.NOISE_LEVELS:
                copies = self.noise[(d, p)]
                self.assertEqual(len(copies), 50)
                self.assertTrue(all(len(c) == 48 for c in copies))

    def test_nombre_exact_de_pixels_inverses(self):
        for d, (x, _) in enumerate(self.examples):
            for p in p1.NOISE_LEVELS:
                for c in self.noise[(d, p)]:
                    diff = sum(a != b for a, b in zip(c, x))
                    self.assertEqual(diff, (48 * p + 50) // 100, f"chiffre {d}, p={p}")

    def test_cas_limites_0_et_100_pourcent(self):
        for d, (x, _) in enumerate(self.examples):
            self.assertTrue(all(c == x for c in self.noise[(d, 0)]))
            self.assertTrue(all(c == [1 - v for v in x] for c in self.noise[(d, 100)]))

    def test_n_flips(self):
        attendu = {0: 0, 10: 5, 20: 10, 30: 14, 40: 19, 50: 24,
                   60: 29, 70: 34, 80: 38, 90: 43, 100: 48}
        self.assertEqual({p: p1.n_flips(p) for p in p1.NOISE_LEVELS}, attendu)

    def test_evaluation_ne_modifie_pas_les_poids(self):
        w_avant, b_avant = list(self.w), self.b
        p1.evaluate_noise(self.noise, lambda x: p1.decision(x, self.w, self.b))
        self.assertEqual(self.w, w_avant)
        self.assertEqual(self.b, b_avant)

    def test_zero_pourcent_bruit_zero_erreur(self):
        res = p1.evaluate_noise(self.noise, lambda x: p1.decision(x, self.w, self.b))
        self.assertEqual(res[0][0]["rate"], 0.0)
        self.assertEqual(res[0][1]["rate"], 0.0)

    def test_taux_coherents(self):
        res = p1.evaluate_noise(self.noise, lambda x: p1.decision(x, self.w, self.b))
        for p in p1.NOISE_LEVELS:
            for d in (0, 1):
                r = res[p][d]
                self.assertEqual(r["n"], 50)
                self.assertAlmostEqual(r["rate"], 100 * r["errors"] / 50)
                self.assertTrue(0 <= r["rate"] <= 100)

    def test_classifieur_bidon(self):
        # Un "classifieur" qui répond toujours 1 : 100 % d'erreur sur les 0, 0 % sur les 1
        res = p1.evaluate_noise(self.noise, lambda x: 1)
        for p in p1.NOISE_LEVELS:
            self.assertEqual(res[p][0]["rate"], 100.0)
            self.assertEqual(res[p][1]["rate"], 0.0)

    def test_export_csv(self):
        res = p1.evaluate_noise(self.noise, lambda x: p1.decision(x, self.w, self.b))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bruit.csv"
            p1.save_noise_csv(res, path)
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 22)                  # 11 niveaux x 2 chiffres
        self.assertEqual(list(rows[0]), ["p", "digit", "n_flips", "errors", "n", "error_rate"])


if __name__ == "__main__":
    unittest.main()