"""Tests de l'ÉTAPE 3 (dix classes, Widrow-Hoff sur 10 sorties)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "perceptron" / "3-Separation_dix_classes"))
import dix_classes as dc  # noqa: E402


class TestDonnees(unittest.TestCase):
    def test_dix_motifs_distincts_et_ordonnes(self):
        ex = dc.load_patterns()
        self.assertEqual([d for _, d in ex], list(range(10)))
        self.assertTrue(all(len(x) == 48 for x, _ in ex))
        self.assertEqual(len({tuple(x) for x, _ in ex}), 10)

    def test_one_hot(self):
        self.assertEqual(dc.one_hot(2), [0, 0, 1, 0, 0, 0, 0, 0, 0, 0])   # exemple du sujet
        for k in range(10):
            d = dc.one_hot(k)
            self.assertEqual((sum(d), d[k]), (1, 1))
        with self.assertRaises(ValueError):
            dc.one_hot(10)


class TestModele(unittest.TestCase):
    def test_480_poids_10_biais(self):
        W, b = dc.init_params()
        self.assertEqual((len(W), len(W[0])), (10, 48))
        self.assertEqual(sum(len(r) for r in W), 480)
        self.assertEqual(b, [0.0] * 10)
        self.assertTrue(all(-0.1 <= w <= 0.1 for r in W for w in r))

    def test_init_reproductible(self):
        self.assertEqual(dc.init_params(42), dc.init_params(42))
        self.assertNotEqual(dc.init_params(42), dc.init_params(43))

    def test_scores_a_la_main(self):
        W = [[1.0, 2.0], [0.5, -1.0], [0.0, 0.0]]
        b = [0.0, 1.0, -0.5]
        self.assertEqual(dc.scores([1, 1], W, b), [3.0, 0.5, -0.5])

    def test_argmax_egalite_plus_petit_indice(self):
        self.assertEqual(dc.argmax([0.1, 0.7, 0.7, 0.2]), 1)
        self.assertEqual(dc.argmax([0.0] * 10), 0)
        self.assertEqual(dc.argmax([-3, -1, -2]), 1)

    def test_update_a_la_main(self):
        # 2 pixels, 3 sorties, cible = classe 1, eta = 0.1
        x, W, b = [1, 0], [[0.2, 0.3], [0.0, 0.0], [-0.1, 0.4]], [0.0, 0.0, 0.0]
        W2, b2, a, delta = dc.update(x, W, b, 1, eta=0.1)
        self.assertEqual(a, [0.2, 0.0, -0.1])
        for got, exp in zip(delta, [0.2, -1.0, -0.1]):          # δ = a - d
            self.assertAlmostEqual(got, exp)
        for got, exp in zip([r[0] for r in W2], [0.18, 0.1, -0.09]):
            self.assertAlmostEqual(got, exp)
        self.assertEqual([r[1] for r in W2], [0.3, 0.0, 0.4])   # pixel éteint : inchangé
        for got, exp in zip(b2, [-0.02, 0.1, 0.01]):
            self.assertAlmostEqual(got, exp)

    def test_update_utilise_les_scores_avant_correction(self):
        # Si on corrigeait la sortie 0 avant de calculer les autres, les δ changeraient.
        W, b = dc.init_params()
        x, _ = dc.load_patterns()[3]
        a_avant = dc.scores(x, W, b)
        _, _, a, delta = dc.update(x, W, b, 3)
        self.assertEqual(a, a_avant)
        self.assertEqual(delta, [ai - di for ai, di in zip(a_avant, dc.one_hot(3))])

    def test_update_ne_modifie_pas_les_entrees(self):
        W, b = dc.init_params()
        W0, b0 = [list(r) for r in W], list(b)
        dc.update(dc.load_patterns()[0][0], W, b, 0)
        self.assertEqual((W, b), (W0, b0))

    def test_perte_a_la_main(self):
        # un pixel, deux sorties, W = 0, b = [0.5, 0.5] : a = [0.5, 0.5] pour tout x
        W, b = [[0.0], [0.0]], [0.5, 0.5]
        L = dc.loss([([1], 0), ([1], 1)], W, b)
        self.assertAlmostEqual(L, (0.25 + 0.25 + 0.25 + 0.25) / 4)   # = 0.25

    def test_perte_nulle_si_scores_egaux_aux_cibles(self):
        W, b = [[0.0], [0.0]], [1.0, 0.0]
        self.assertEqual(dc.loss([([1], 0)], W, b), 0.0)


class TestEntrainement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = dc.load_patterns()
        cls.W0, cls.b0 = dc.init_params()
        cls.res = dc.train(cls.examples, cls.W0, cls.b0, max_epochs=100)

    def test_dix_motifs_appris(self):
        self.assertEqual(self.res["correct_history"][-1], 10)
        self.assertEqual(dc.count_correct(self.examples, self.res["W"], self.res["b"]), 10)

    def test_perte_diminue(self):
        L = self.res["loss_history"]
        self.assertLess(L[-1], L[0])
        self.assertLess(L[-1], 0.1)
        self.assertEqual(len(L), self.res["epochs"] + 1)   # L[0] = avant apprentissage

    def test_poids_initiaux_intacts(self):
        self.assertEqual((self.W0, self.b0), dc.init_params())

    def test_entrainement_reproductible(self):
        res2 = dc.train(self.examples, self.W0, self.b0, max_epochs=100)
        self.assertEqual(res2["W"], self.res["W"])

    def test_arret_sur_le_seuil(self):
        # L0 = 0.674 > 0.5 puis L1 = 0.458 <= 0.5 : arrêt après une seule époque
        res = dc.train(self.examples, self.W0, self.b0, tol=0.5)
        self.assertEqual(res["epochs"], 1)
        self.assertTrue(res["converged"])
        # si la perte initiale est déjà sous le seuil, aucune époque
        self.assertEqual(dc.train(self.examples, self.W0, self.b0, tol=1.0)["epochs"], 0)

    def test_divergence_detectee(self):
        res = dc.train(self.examples, self.W0, self.b0, eta=1.0, max_epochs=50)
        self.assertTrue(res["diverged"])
        self.assertFalse(res["converged"])


class TestConfusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ex = dc.load_patterns()
        W0, b0 = dc.init_params()
        res = dc.train(ex, W0, b0, max_epochs=100)
        cls.W, cls.b = res["W"], res["b"]
        cls.noise = dc.etape1.load_noise(digits=tuple(range(10)))
        cls.M = dc.confusion_matrix(cls.noise, cls.W, cls.b)

    def test_50_essais_par_ligne(self):
        self.assertEqual([sum(r) for r in self.M], [50] * 10)
        self.assertEqual(sum(map(sum, self.M)), 500)

    def test_bruit_a_0_pourcent_tout_correct(self):
        M0 = dc.confusion_matrix(self.noise, self.W, self.b, p=0)
        self.assertEqual(dc.accuracy(M0), 100.0)

    def test_evaluation_ne_modifie_pas_les_poids(self):
        W, b = [list(r) for r in self.W], list(self.b)
        dc.confusion_matrix(self.noise, self.W, self.b)
        self.assertEqual((self.W, self.b), (W, b))

    def test_accuracy_et_confusions(self):
        M = [[3, 1], [2, 4]]
        self.assertAlmostEqual(dc.accuracy(M), 70.0)
        self.assertEqual(dc.top_confusions(M), [(1, 0, 2), (0, 1, 1)])

    def test_classifieur_constant_10_pourcent(self):
        # Référence sans apprentissage : toujours répondre 0 -> 50 bons sur 500.
        W = [[0.0] * 48 for _ in range(10)]
        b = [1.0] + [0.0] * 9
        self.assertAlmostEqual(dc.accuracy(dc.confusion_matrix(self.noise, W, b)), 10.0)


if __name__ == "__main__":
    unittest.main()
