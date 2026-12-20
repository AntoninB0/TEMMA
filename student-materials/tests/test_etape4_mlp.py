"""Tests de l'ÉTAPE 4 (perceptron multicouche 784 -> 100 -> 10).
Les tests MNIST sont sautés si data/mnist n'est pas téléchargé (ex. en CI)."""
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "perceptron" / "4-Perceptron_multicouches"))
import mlp  # noqa: E402
import verification as ver  # noqa: E402
import debug_update  # noqa: E402

HAS_MNIST = (mlp.MNIST_DIR / "train-images-idx3-ubyte").exists()


class TestSigmoide(unittest.TestCase):
    def test_valeurs(self):
        self.assertEqual(mlp.sigmoid(0), 0.5)
        self.assertAlmostEqual(mlp.sigmoid(2) + mlp.sigmoid(-2), 1.0)
        self.assertAlmostEqual(mlp.sigmoid(1), 1 / (1 + math.exp(-1)))

    def test_pas_de_debordement(self):
        self.assertEqual(mlp.sigmoid(1000), 1.0)
        self.assertEqual(mlp.sigmoid(-1000), 0.0)


class TestParametres(unittest.TestCase):
    def test_tailles_et_bornes(self):
        p = mlp.init_params(42)
        self.assertEqual((len(p["W1"]), len(p["W1"][0])), (100, 784))
        self.assertEqual((len(p["W2"]), len(p["W2"][0])), (10, 100))
        self.assertEqual((p["b1"], p["b2"]), ([0.0] * 100, [0.0] * 10))
        self.assertTrue(all(abs(w) <= 1 / 28 for r in p["W1"] for w in r))   # 1/√784
        self.assertTrue(all(abs(w) <= 1 / 10 for r in p["W2"] for w in r))   # 1/√100
        self.assertEqual(len(mlp.flatten(p)), 79510)
        self.assertEqual(mlp.N_PARAMS, 79510)

    def test_graine(self):
        self.assertEqual(mlp.init_params(42), mlp.init_params(42))
        self.assertNotEqual(mlp.init_params(42), mlp.init_params(43))

    def test_flatten_unflatten(self):
        theta = [float(i) for i in range(12)]
        self.assertEqual(mlp.flatten(mlp.unflatten(theta, 2, 2, 2)), theta)
        p = mlp.unflatten(theta, 2, 2, 2)
        self.assertEqual(p["W1"], [[0.0, 1.0], [2.0, 3.0]])   # ordre de toy_case.json
        self.assertEqual(p["b2"], [10.0, 11.0])


class TestReseau222(unittest.TestCase):
    """Petit réseau de toy_case.json, vérifié aussi sur papier."""
    theta = ver.TOY["parameters"]

    def test_propagation_a_la_main(self):
        t = ver.trace()
        self.assertEqual([round(v, 10) for v in t["u"]], [0.3, -0.5])   # 0,2×1 + 0,1 ; −0,3×1 − 0,2
        self.assertAlmostEqual(t["z"][0], 1 / (1 + math.exp(-0.3)))
        v0 = 0.5 * t["z"][0] - 0.6 * t["z"][1] + 0.05
        self.assertAlmostEqual(t["v"][0], v0)
        self.assertAlmostEqual(t["s"][0], mlp.sigmoid(v0))
        self.assertAlmostEqual(t["L"], 0.5 * ((1 - t["s"][0]) ** 2 + t["s"][1] ** 2))

    def test_deltas_a_la_main(self):
        t = ver.trace()
        s, z = t["s"], t["z"]
        self.assertAlmostEqual(t["delta_out"][0], (s[0] - 1) * s[0] * (1 - s[0]))
        self.assertAlmostEqual(t["delta_hid"][0],
                               z[0] * (1 - z[0]) * (0.5 * t["delta_out"][0] - 0.7 * t["delta_out"][1]))

    def test_gradient_contre_differences_finies(self):
        rows = ver.check_gradient(self.theta, ver.toy_loss, ver.toy_gradient)
        self.assertTrue(all(r["passed"] for r in rows), [r for r in rows if not r["passed"]])

    def test_gradient_aleatoire(self):
        rng = random.Random(7)
        for _ in range(5):
            th = [rng.uniform(-2, 2) for _ in range(12)]
            x, d = [rng.random(), rng.random()], [1, 0]
            rows = ver.check_gradient(th, lambda t: ver.toy_loss(t, x, d),
                                      lambda t: ver.toy_gradient(t, x, d))
            self.assertTrue(all(r["passed"] for r in rows))

    def test_train_step_tous_les_gradients_avant_les_mises_a_jour(self):
        # train_step doit donner exactement θ - η ∇L(θ) avec ∇L calculé à l'ancien θ.
        p = mlp.unflatten(self.theta, 2, 2, 2)
        mlp.train_step(ver.TOY["inputs"], ver.TOY["target"], p, 0.5)
        attendu = ver.update_corrige(self.theta, ver.toy_gradient(self.theta), 0.5)
        for a, b in zip(mlp.flatten(p), attendu):
            self.assertAlmostEqual(a, b, places=12)

    def test_la_perte_baisse(self):
        t = ver.trace()
        self.assertLess(t["L_after"], t["L"])


class TestDebugUpdate(unittest.TestCase):
    """Exercice : debug_update.update oublie les 2 derniers paramètres (b2)."""

    def test_defaut_detecte_par_le_banc(self):
        rows = ver.check_update(debug_update.update)
        echecs = [ver.NAMES[r["index"]] for r in rows if not r["passed"]]
        self.assertEqual(echecs, ["b2[0]", "b2[1]"])

    def test_b2_ne_bouge_pas_avec_la_version_fournie(self):
        th = ver.TOY["parameters"]
        new = debug_update.update(th, ver.toy_gradient(th), 0.01)
        self.assertEqual(new[10:], th[10:])

    def test_version_corrigee_passe(self):
        self.assertTrue(all(r["passed"] for r in ver.check_update(ver.update_corrige)))


class TestInferenceEtPoids(unittest.TestCase):
    def test_sorties_golden(self):
        """Poids de secours : nos sorties == sorties C de référence (tolérance imposée)."""
        cases = json.loads((ROOT / "golden.json").read_text())
        cache = {}
        for c in cases:
            p = cache.setdefault(c["seed"], mlp.load_weights(ROOT / "weights" / f"seed{c['seed']}.bin"))
            s = mlp.forward([v / 255 for v in c["pixels"]], p)[1]
            for out, ref in zip(s, c["outputs"]):
                self.assertTrue(mlp.golden_ok(out, ref), (c["seed"], c["index"], out, ref))

    def test_forward_creux_egal_dense(self):
        rng = random.Random(1)
        p = mlp.init_params(42)
        x = [0.0 if rng.random() < 0.8 else rng.random() for _ in range(784)]
        dense = [(j, v) for j, v in enumerate(x)]
        self.assertEqual(mlp.forward(x, p), mlp.forward(x, p, dense))

    def test_sauver_relire(self):
        p = mlp.init_params(3)
        p["b2"][4] = 0.125
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "w.bin"
            self.assertEqual(mlp.save_weights(p, path), 318060)
            self.assertEqual(path.read_bytes()[:8], b"INEMMLP1")
            back = mlp.load_weights(path)
        self.assertEqual(back["b2"][4], 0.125)
        for a, b in zip(mlp.flatten(p), mlp.flatten(back)):
            self.assertLessEqual(abs(a - b), 1e-7 * max(1.0, abs(a)))   # arrondi float32 seulement

    def test_argmax_egalite(self):
        p = mlp.unflatten([0.0] * 79510)       # toutes les sorties valent 0,5
        self.assertEqual(mlp.predict([0.0] * 784, p), 0)

    def test_evaluate_ne_modifie_pas(self):
        p = mlp.init_params(42)
        avant = mlp.flatten(p)
        L, acc = mlp.evaluate([[0.5] * 784] * 3, [1, 2, 3], p)
        self.assertEqual(mlp.flatten(p), avant)
        self.assertGreater(L, 0)


@unittest.skipUnless(HAS_MNIST, "MNIST absent : lancer python3 fetch_mnist.py data/mnist")
class TestMNIST(unittest.TestCase):
    def test_lecture_et_dimensions(self):
        X, Y = mlp.load_split("train", 0, 3)
        self.assertEqual([len(x) for x in X], [784] * 3)
        self.assertEqual(Y, [5, 0, 4])                       # trois premiers labels MNIST
        self.assertTrue(all(0.0 <= v <= 1.0 for x in X for v in x))
        self.assertEqual(max(X[0]), 1.0)

    def test_index_validation_comme_golden(self):
        cases = json.loads((ROOT / "golden.json").read_text())[:3]
        X, Y = mlp.load_split("train", 5000, 5003)
        for c, x, y in zip(cases, X, Y):
            self.assertEqual(y, c["label"])
            self.assertEqual([round(v * 255) for v in x], c["pixels"])

    def test_partitions_disjointes(self):
        self.assertEqual(mlp.TRAIN[1], mlp.VALID[0])         # 0..4999 puis 5000..5999

    def test_hors_bornes(self):
        with self.assertRaises(ValueError):
            mlp.read_images(mlp.MNIST_DIR / "t10k-images-idx3-ubyte", 9999, 2)

    def test_un_pas_sur_mnist_baisse_la_perte(self):
        X, Y = mlp.load_split("train", 0, 1)
        p = mlp.init_params(42)
        d = mlp.one_hot(Y[0])
        avant = mlp.example_loss(mlp.forward(X[0], p)[1], d)
        mlp.train_step(X[0], d, p, 0.3)
        self.assertLess(mlp.example_loss(mlp.forward(X[0], p)[1], d), avant)


if __name__ == "__main__":
    unittest.main()
