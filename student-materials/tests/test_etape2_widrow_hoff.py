"""Tests de l'ÉTAPE 2 uniquement (règle de Widrow-Hoff)."""
import contextlib
import csv
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "perceptron" / "2-Separation_deux_classes"))
import widrow_hoff as wh  # noqa: E402  (importe aussi l'étape 1 : wh.etape1)


class TestRegle(unittest.TestCase):
    """Exemple du sujet : x=[1,0], w=[0.2,-0.1], b=-0.5, d=1, eta=0.01."""
    x, w, b, d = [1, 0], [0.2, -0.1], -0.5, 1

    def test_prediction_seuil_0_5(self):
        self.assertEqual(wh.prediction(0.5), 1)        # égalité -> classe 1
        self.assertEqual(wh.prediction(0.4999), 0)
        self.assertEqual(wh.prediction(-3.0), 0)
        self.assertEqual(wh.prediction(7.0), 1)        # le score n'est pas borné à [0;1]

    def test_update_exemple_papier(self):
        w2, b2, a, delta = wh.wh_update(self.x, self.w, self.b, self.d, eta=0.01)
        self.assertAlmostEqual(a, -0.3)
        self.assertAlmostEqual(delta, -1.3)            # δ = a - d
        self.assertAlmostEqual(w2[0], 0.213)           # 0.2 - 0.01 * (-1.3) * 1
        self.assertAlmostEqual(w2[1], -0.1)            # pixel éteint : inchangé
        self.assertAlmostEqual(b2, -0.487)             # -0.5 - 0.01 * (-1.3)

    def test_update_ne_modifie_pas_les_entrees(self):
        w, b = list(self.w), self.b
        wh.wh_update(self.x, w, b, self.d)
        self.assertEqual((w, b), (self.w, self.b))

    def test_difference_avec_le_perceptron(self):
        # a=0.5, d=1 : le perceptron est correct (a>=0 -> 1) donc ne corrige rien,
        # alors que Widrow-Hoff corrige encore (δ = 0.5 - 1 = -0.5).
        x, w, b, d = [1, 0], [1.0, 0.0], -0.5, 1
        wp, bp, ep = wh.etape1.update(x, w, b, d)
        self.assertEqual((wp, bp, ep), (w, b, 0))
        ww, bw, a, delta = wh.wh_update(x, w, b, d)
        self.assertAlmostEqual(delta, -0.5)
        self.assertNotEqual(ww, w)
        self.assertNotEqual(bw, b)

    def test_pas_de_correction_si_score_egal_cible(self):
        w2, b2, a, delta = wh.wh_update([1, 0], [1.0, 0.0], 0.0, 1)    # a = 1 = d
        self.assertEqual(delta, 0.0)
        self.assertEqual((w2, b2), ([1.0, 0.0], 0.0))

    def test_perte_a_la_main(self):
        # deux motifs d'un pixel, avec w=[1] et b=0 on a a = x :
        # a0 = 0.2 (cible 0) et a1 = 0.6 (cible 1)
        examples = [([0.2], 0), ([0.6], 1)]
        L = wh.loss(examples, [1.0], 0.0)
        self.assertAlmostEqual(L, (0.2 ** 2 + 0.4 ** 2) / 4)          # = 0.05

    def test_perte_ne_leve_pas_d_overflow(self):
        # score énorme : la perte vaut inf mais ne plante pas (c'est ce qui permet de détecter l'explosion)
        L = wh.loss([([1.0], 0)], [1e200], 0.0)
        self.assertFalse(math.isfinite(L))

    def test_stabilite(self):
        examples = wh.etape1.load_examples(ROOT / "patterns")
        s = wh.stability(examples, 0.01)
        self.assertEqual([n2 for n2, _, _ in s], [17, 10])             # pixels actifs + 1
        self.assertTrue(all(ok for _, _, ok in s))
        self.assertFalse(all(ok for _, _, ok in wh.stability(examples, 0.2)))


class TestEntrainement(unittest.TestCase):
    def setUp(self):
        self.examples = wh.etape1.load_examples(ROOT / "patterns")
        self.w0 = wh.etape1.init_params()

    def test_part_des_memes_poids_initiaux_que_l_etape_1(self):
        self.assertEqual(self.w0, wh.etape1.init_params(42))
        self.assertEqual(wh.BIAS, -0.5)
        self.assertEqual(wh.ETA, 0.01)

    def test_convergence(self):
        r = wh.train(self.examples, self.w0, wh.BIAS)
        self.assertTrue(r["converged"])
        self.assertFalse(r["diverged"])
        self.assertLessEqual(r["loss_history"][-1], wh.TOL)
        self.assertLess(r["loss_history"][-1], r["loss_history"][0])
        self.assertEqual(len(r["loss_history"]), r["epochs"] + 1)
        self.assertEqual(wh.count_errors(self.examples, r["w"], r["b"]), 0)

    def test_scores_proches_des_cibles(self):
        r = wh.train(self.examples, self.w0, wh.BIAS)
        (x0, _), (x1, _) = self.examples
        self.assertLess(abs(wh.score(x0, r["w"], r["b"]) - 0), 0.1)
        self.assertLess(abs(wh.score(x1, r["w"], r["b"]) - 1), 0.1)

    def test_poids_initiaux_intacts_et_reproductible(self):
        copie = list(self.w0)
        r1 = wh.train(self.examples, self.w0, wh.BIAS)
        r2 = wh.train(self.examples, self.w0, wh.BIAS)
        self.assertEqual(self.w0, copie)
        self.assertEqual(r1, r2)

    def test_limite_d_epoques(self):
        r = wh.train(self.examples, self.w0, wh.BIAS, max_epochs=3)
        self.assertEqual(r["epochs"], 3)
        self.assertFalse(r["converged"])

    def test_detection_de_divergence(self):
        # η trop grand : η‖x̄‖² = 3.4 > 2 pour le motif 0 -> la perte explose
        r = wh.train(self.examples, self.w0, wh.BIAS, eta=0.2)
        self.assertTrue(r["diverged"])
        self.assertFalse(r["converged"])
        self.assertLess(r["epochs"], wh.MAX_EPOCHS)       # arrêt anticipé

    def test_essai_de_secours_eta_0_001(self):
        r = wh.train(self.examples, self.w0, wh.BIAS, eta=wh.ETA_SECOURS)
        self.assertFalse(r["diverged"])
        self.assertTrue(r["converged"])


class TestBruitEtComparaison(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT / "noise.csv").exists():
            raise unittest.SkipTest("noise.csv introuvable")
        cls.e1 = wh.etape1
        cls.examples = cls.e1.load_examples(ROOT / "patterns")
        cls.noise = cls.e1.load_noise(ROOT / "noise.csv")
        w0 = cls.e1.init_params()
        r = wh.train(cls.examples, w0, wh.BIAS)
        cls.w, cls.b = r["w"], r["b"]
        cls.wp, cls.bp, *_ = cls.e1.train(cls.examples, w0, wh.BIAS)

    def _classify(self, x):
        return wh.prediction(wh.score(x, self.w, self.b))

    def test_memes_copies_que_l_etape_1(self):
        # même fichier, même chargeur : 50 copies par (chiffre, p) pour les deux règles
        self.assertEqual(sorted(self.noise), sorted((d, p) for d in (0, 1)
                                                    for p in self.e1.NOISE_LEVELS))
        self.assertTrue(all(len(v) == 50 for v in self.noise.values()))

    def test_evaluation_sans_apprentissage(self):
        w_avant, b_avant = list(self.w), self.b
        self.e1.evaluate_noise(self.noise, self._classify)
        self.assertEqual((self.w, self.b), (w_avant, b_avant))

    def test_zero_pourcent_bruit(self):
        res = self.e1.evaluate_noise(self.noise, self._classify)
        self.assertEqual(res[0][0]["rate"], 0.0)
        self.assertEqual(res[0][1]["rate"], 0.0)

    def test_les_deux_regles_classent_bien_les_motifs_propres(self):
        for d, (x, _) in enumerate(self.examples):
            self.assertEqual(self._classify(x), d)
            self.assertEqual(self.e1.decision(x, self.wp, self.bp), d)

    def test_exports_csv(self):
        res_w = self.e1.evaluate_noise(self.noise, self._classify)
        res_p = self.e1.evaluate_noise(self.noise,
                                       lambda x: self.e1.decision(x, self.wp, self.bp))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bruit2.csv"
            wh.save_noise_both_csv(res_p, res_w, path)
            with open(path, newline="") as f:
                rows = list(csv.DictReader(f))
            path2 = Path(tmp) / "perte.csv"
            wh.save_loss_csv([1.0, 0.5], [1, 0], path2)
            with open(path2, newline="") as f:
                rows2 = list(csv.DictReader(f))
        self.assertEqual(len(rows), 44)                  # 2 méthodes x 11 niveaux x 2 chiffres
        self.assertEqual({r["methode"] for r in rows}, {"perceptron", "widrow_hoff"})
        self.assertEqual(len(rows2), 2)


if __name__ == "__main__":
    unittest.main()