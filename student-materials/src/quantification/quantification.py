# Recherche : à partir de combien de bits la reconnaissance se dégrade-t-elle ?

# On prend les poids appris (float32), on les arrondit sur B bits, on les reconstruit
# en nombres décimaux, puis on mesure la reconnaissance sur MNIST propre et bruité.
# Python pur, sans NumPy.

# Formules de l'énoncé :
#     Q = 2^(B-1) - 1 ;  s = max|w| / Q  (s = 1 si tout est nul)
#     q = borne(arrondi(w / s), -Q, Q) ;  w_chapeau = s * q
# Arrondi : au plus proche, à mi-distance en s'éloignant de zéro. Biais inchangés.

# Lancer depuis student-materials/ (après avoir téléchargé MNIST dans data/mnist) :
#     python3 src/quantification/quantification.py
# Test rapide du programme sur peu d'images (résultat à NE PAS conserver) :
#     python3 src/quantification/quantification.py --n 200 --out /tmp/essai.csv

import argparse
import csv
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "perceptron" / "4-Perceptron_multicouches"))
import tools  # noqa: E402
import mlp    # noqa: E402

SEEDS = (42, 43, 44)
BITS = (8, 4, 2)               # 32 bits = référence, traitée à part
MODES = ("global", "layer")    # échelle commune à W1 et W2 / une échelle par couche
NOISE_SEED = 2026


# ---------------------------------------------------------------- quantification
def borne_q(bits):
    """Plus grande valeur positive du code : Q = 2^(B-1) - 1."""
    return 2 ** (bits - 1) - 1


def echelle(valeurs, bits):
    """s = max|w| / Q ; s = 1 si tous les poids du groupe sont nuls."""
    m = max((abs(w) for w in valeurs), default=0.0)
    return m / borne_q(bits) if m > 0 else 1.0


def arrondi(v):
    """Arrondi au plus proche ; une moitié exacte s'éloigne de zéro (0,5 -> 1 ; -0,5 -> -1)."""
    r = math.floor(abs(v) + 0.5)
    return -r if v < 0 else r


def code(w, s, Q):
    """Entier q = borne(arrondi(w / s), -Q, Q)."""
    return max(-Q, min(Q, arrondi(w / s)))


def reconstruire(valeurs, s, Q):
    """Poids reconstruits w_chapeau = s * q."""
    return [s * code(w, s, Q) for w in valeurs]


def quantifier_modele(p, bits, mode):
    """Copie du modèle dont les MATRICES sont quantifiées ; biais inchangés."""
    Q = borne_q(bits)
    w1 = [w for r in p["W1"] for w in r]
    w2 = [w for r in p["W2"] for w in r]
    if mode == "global":
        s1 = s2 = echelle(w1 + w2, bits)
    elif mode == "layer":
        s1, s2 = echelle(w1, bits), echelle(w2, bits)
    else:
        raise ValueError(f"mode inconnu : {mode}")
    return {"W1": [reconstruire(r, s1, Q) for r in p["W1"]], "b1": p["b1"][:],
            "W2": [reconstruire(r, s2, Q) for r in p["W2"]], "b2": p["b2"][:]}


# ---------------------------------------------------------------- données
def charger_test(data_dir, n):
    """n premières images de test, propres et bruitées (78 pixels inversés, graine 2026)."""
    d = Path(data_dir)
    img_file = d / "t10k-images-idx3-ubyte"
    labels = mlp.read_labels(d / "t10k-labels-idx1-ubyte", 0, n)
    propres = mlp.read_images(img_file, 0, n)
    brut = tools.mnist_noisy_pixels(img_file, seed=NOISE_SEED)   # 10 000 x 784 octets, sans en-tête
    bruitees = [[p / 255.0 for p in brut[784 * r:784 * (r + 1)]] for r in range(n)]
    return labels, propres, bruitees


def evaluer(p, labels, images, nzs):
    """Reconnaissance (%) sans mise à jour des poids."""
    return mlp.evaluate(images, labels, p, nzs)[1]


# ---------------------------------------------------------------- campagne
def campagne(data_dir, pattern, n, sortie):
    labels, propres, bruitees = charger_test(data_dir, n)
    nz_p = [mlp.sparse(x) for x in propres]    # calculés une seule fois
    nz_b = [mlp.sparse(x) for x in bruitees]

    lignes = []
    t0 = time.time()
    for seed in SEEDS:
        chemin = ROOT / pattern.format(seed=seed)
        p32 = mlp.load_weights(chemin)
        variantes = [(32, "fp32", p32)] + [
            (b, m, quantifier_modele(p32, b, m)) for b in BITS for m in MODES]
        for bits, mode, p in variantes:
            ac = evaluer(p, labels, propres, nz_p)
            an = evaluer(p, labels, bruitees, nz_b)
            lignes.append((seed, bits, mode, round(ac, 2), round(an, 2), n))
            print(f"graine {seed} | {bits:>2} bits | {mode:<6} | propre {ac:6.2f} % | "
                  f"bruité {an:6.2f} % | {time.time() - t0:6.0f} s", flush=True)

    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with open(sortie, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "bits", "scale_mode", "acc_clean", "acc_noisy", "n"])
        w.writerows(lignes)
    print(f"Écrit : {sortie}")
    return lignes


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", default=str(ROOT / "data" / "mnist"))
    a.add_argument("--weights", default="artifacts/etape4_seed{seed}_eta0.3.bin",
                   help="modèle de chemin relatif à student-materials ; "
                        "ex. weights/seed{seed}.bin pour les poids de secours")
    a.add_argument("--n", type=int, default=10000, help="images de test (10000 pour le vrai résultat)")
    a.add_argument("--out", default=str(ROOT / "artifacts" / "quantification.csv"))
    args = a.parse_args()
    campagne(args.data, args.weights, args.n, args.out)