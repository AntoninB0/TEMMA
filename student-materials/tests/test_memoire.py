# Tests du comptage mémoire (bloc final)
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "embarque"))
import compter_memoire as cm  # noqa: E402


def val(lignes, nom):
    return next(l[2] for l in lignes if l[0] == nom)


class TestMemoire(unittest.TestCase):
    def setUp(self):
        self.l = cm.compter()

    def test_total_parametres(self):
        self.assertEqual(val(self.l, "Matrices W"), 79_400)
        self.assertEqual(val(self.l, "Biais b1 + b2"), 110)
        self.assertEqual(val(self.l, "Total paramètres"), 79_510)

    def test_volumes_float32_et_int8(self):
        self.assertEqual(val(self.l, "Tout en float32"), 318_040)
        self.assertEqual(val(self.l, "Matrices en int8"), 79_400)
        self.assertEqual(val(self.l, "Biais restent en float32"), 440)

    def test_totaux_quantifies(self):
        self.assertEqual(val(self.l, "Total quantifié (échelle globale)"), 79_844)
        self.assertEqual(val(self.l, "Total quantifié (échelles par couche)"), 79_848)

    def test_tampons(self):
        self.assertEqual(val(self.l, "Tampons d'inférence"), 3_576)

    def test_placement_rp2040(self):
        self.assertEqual(val(self.l, "SRAM RP2040"), 270_336)
        self.assertEqual(val(self.l, "Flash RP2040"), 2_097_152)
        # float32 copiés en RAM : dépasse la SRAM ; int8 en RAM : tient
        self.assertGreater(val(self.l, "float32 copiés en RAM : part de la SRAM"), 100)
        self.assertLess(val(self.l, "int8 copiés en RAM : part de la SRAM"), 100)

    def test_taille_fichier_poids(self):
        # Fichier de poids = 79 510 float32 + 20 octets d'en-tête (README).
        poids = Path(__file__).resolve().parents[1] / "weights" / "seed42.bin"
        if not poids.exists():
            self.skipTest("weights/seed42.bin absent")
        self.assertEqual(poids.stat().st_size, 318_040 + cm.ENTETE_FICHIER)

    def test_statuts_valides(self):
        self.assertTrue(all(l[4] in ("calculé", "mesuré") for l in self.l))


if __name__ == "__main__":
    unittest.main()