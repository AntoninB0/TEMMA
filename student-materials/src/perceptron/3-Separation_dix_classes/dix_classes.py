"""Étape 3 : dix neurones linéaires (un par chiffre) appris avec Widrow-Hoff.

48 pixels -> 10 scores a_i -> la classe prédite est argmax_i a_i.

    a_i = Σj W[i][j] x_j + b_i
    δ_i = a_i - d_i
    W[i][j] <- W[i][j] - η δ_i x_j ;  b_i <- b_i - η δ_i

Les dix δ sont calculés à partir des scores AVANT la mise à jour.
"""

import csv
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "1-Generalisation"))
from tools import DIGITS, read_pattern  # noqa: E402  (lecteur fourni : classes 0 à 9)
import perceptron as etape1  # noqa: E402  (on réutilise load_noise)

N_PIXELS = 48
N_CLASSES = 10
SEED = 42
ETA = 0.01
MAX_EPOCHS = 1000
TOL = 1e-4               # on arrête si L <= 1e-4
NOISE_P = 10             # 10 % de bruit pour la matrice de confusion
DIVERGENCE = 1e6


# données
def load_patterns(pattern_dir=None):
    """Charge les dix motifs dans l'ordre 0..9 -> [(x, chiffre), ...]."""
    pattern_dir = Path(pattern_dir) if pattern_dir else ROOT / "patterns"
    examples = []
    for digit, name in enumerate(DIGITS):
        x, label = read_pattern(pattern_dir / f"{name}.txt")
        if label != digit:
            raise ValueError(f"{name}.txt : classe {label} au lieu de {digit}")
        examples.append((x, label))
    return examples


def one_hot(digit, n=N_CLASSES):
    """Vecteur cible : 1 dans la case du chiffre, 0 ailleurs."""
    if not 0 <= digit < n:
        raise ValueError(f"chiffre {digit} hors de 0..{n - 1}")
    return [1 if i == digit else 0 for i in range(n)]


# paramètres
def init_params(seed=SEED, n_classes=N_CLASSES, n_pixels=N_PIXELS):
    """W : 10 lignes x 48 colonnes, tirées dans [-0.1, 0.1] comme aux étapes 1-2.
    Biais à zéro. W[i][j] relie le pixel j à la sortie i."""
    rng = random.Random(seed)
    W = [[rng.uniform(-0.1, 0.1) for _ in range(n_pixels)] for _ in range(n_classes)]
    b = [0.0] * n_classes
    return W, b


# calculs
def scores(x, W, b):
    """Les dix scores a_i = Σj W[i][j] x_j + b_i."""
    return [bi + sum(wij * xj for wij, xj in zip(row, x)) for row, bi in zip(W, b)]


def argmax(values):
    """Indice du plus grand score ; en cas d'égalité, le plus PETIT indice."""
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best]:   # '>' strict : on garde le premier en cas d'égalité
            best = i
    return best


def predict(x, W, b):
    return argmax(scores(x, W, b))


def update(x, W, b, digit, eta=ETA):
    """Une mise à jour Widrow-Hoff des dix sorties.
    Retourne (W', b', a, δ) sans modifier W ni b."""
    d = one_hot(digit, len(b))
    a = scores(x, W, b)                       # scores avant toute correction
    delta = [ai - di for ai, di in zip(a, d)]
    new_W = [[wij - eta * di * xj for wij, xj in zip(row, x)]
             for row, di in zip(W, delta)]
    new_b = [bi - eta * di for bi, di in zip(b, delta)]
    return new_W, new_b, a, delta


def loss(examples, W, b):
    """L = (1 / 2N) Σk Σi (d_ki - a_ki)², poids figés. N = nombre de motifs."""
    total = 0.0
    for x, digit in examples:
        d = one_hot(digit, len(b))
        total += sum((di - ai) * (di - ai) for di, ai in zip(d, scores(x, W, b)))
    return total / (2 * len(examples))


def count_correct(examples, W, b):
    return sum(1 for x, digit in examples if predict(x, W, b) == digit)


# entraînement
def train(examples, W_init, b_init, eta=ETA, max_epochs=MAX_EPOCHS, tol=TOL, seed=SEED):
    """Une époque = les dix motifs dans un ordre mélangé, une mise à jour par motif.
    Après chaque époque, on mesure L et les classes correctes SANS apprendre.
    Indice 0 des historiques = avant apprentissage."""
    rng = random.Random(seed)
    W = [list(row) for row in W_init]
    b = list(b_init)
    loss_history = [loss(examples, W, b)]
    correct_history = [count_correct(examples, W, b)]
    epoch = 0
    diverged = False

    while loss_history[-1] > tol and epoch < max_epochs:
        epoch += 1
        order = examples[:]
        rng.shuffle(order)
        for x, digit in order:
            W, b, _, _ = update(x, W, b, digit, eta)
        L = loss(examples, W, b)
        loss_history.append(L)
        correct_history.append(count_correct(examples, W, b))
        if not math.isfinite(L) or L > DIVERGENCE:
            diverged = True
            break

    return {"W": W, "b": b, "loss_history": loss_history,
            "correct_history": correct_history, "epochs": epoch,
            "converged": (not diverged) and loss_history[-1] <= tol,
            "diverged": diverged}


# évaluation au bruit
def confusion_matrix(noise, W, b, p=NOISE_P):
    """Matrice 10x10 : ligne = chiffre réel, colonne = chiffre prédit.
    noise : sortie de etape1.load_noise(digits=range(10)). Aucune mise à jour."""
    M = [[0] * N_CLASSES for _ in range(N_CLASSES)]
    for digit in range(N_CLASSES):
        for x in noise[(digit, p)]:
            M[digit][predict(x, W, b)] += 1
    return M


def accuracy(M):
    """Taux de reconnaissance (%) = 100 x bonnes réponses / essais."""
    total = sum(sum(row) for row in M)
    return 100.0 * sum(M[i][i] for i in range(len(M))) / total


def top_confusions(M, k=5):
    """Les k plus grosses cases hors diagonale : (réel, prédit, nombre)."""
    cells = [(M[i][j], i, j) for i in range(len(M)) for j in range(len(M)) if i != j and M[i][j]]
    cells.sort(key=lambda c: (-c[0], c[1], c[2]))
    return [(i, j, n) for n, i, j in cells[:k]]


# sorties
def save_history_csv(res, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss", "correct", "accuracy"])
        for epoch, (L, c) in enumerate(zip(res["loss_history"], res["correct_history"])):
            w.writerow([epoch, f"{L:.8g}", c, f"{100.0 * c / N_CLASSES:.1f}"])


def save_predictions_csv(examples, W, b, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["digit", "predicted", "correct"] + [f"a{i}" for i in range(N_CLASSES)])
        for x, digit in examples:
            a = scores(x, W, b)
            y = argmax(a)
            w.writerow([digit, y, int(y == digit)] + [f"{ai:.6f}" for ai in a])


def save_confusion_csv(M, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reel\\predit"] + list(range(N_CLASSES)) + ["n", "correct_rate"])
        for i, row in enumerate(M):
            w.writerow([i] + row + [sum(row), f"{100.0 * row[i] / sum(row):.1f}"])


def plot_step3(res, M, path):
    """Figure à deux panneaux : reconnaissance des 10 motifs selon l'époque /
    matrice de confusion sur les 500 variantes à 10 %."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    acc = [100.0 * c / N_CLASSES for c in res["correct_history"]]
    ax1.plot(range(len(acc)), acc, color="tab:blue")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Reconnaissance des 10 motifs propres (%)", color="tab:blue")
    ax1.set_ylim(-3, 103)
    ax1.set_title("Apprentissage (Widrow-Hoff, 10 sorties)")
    ax1.grid(alpha=0.3)
    ax1b = ax1.twinx()
    ax1b.semilogy(range(len(res["loss_history"])), res["loss_history"],
                  color="tab:orange", alpha=0.8)
    ax1b.set_ylabel("Perte L (échelle log)", color="tab:orange")

    im = ax2.imshow(M, cmap="Blues", vmin=0, vmax=50)
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            if M[i][j]:
                ax2.text(j, i, M[i][j], ha="center", va="center", fontsize=8,
                         color="white" if M[i][j] > 25 else "black")
    ax2.set_xticks(range(N_CLASSES))
    ax2.set_yticks(range(N_CLASSES))
    ax2.set_xlabel("Chiffre prédit")
    ax2.set_ylabel("Chiffre réel")
    ax2.set_title(f"Confusion à {NOISE_P} % de bruit (50 essais / ligne) : "
                  f"{accuracy(M):.1f} %")
    fig.colorbar(im, ax=ax2, fraction=0.046)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# main
def main():
    art = ROOT / "artifacts"
    figs = ROOT / "figures"
    examples = load_patterns()

    W_init, b_init = init_params()
    n_w = sum(len(row) for row in W_init)
    print(f"contrôle : {n_w} poids, {len(b_init)} biais")

    print("\n*** 3.5 - entraînement ***")
    res = train(examples, W_init, b_init)
    W, b = res["W"], res["b"]
    print(f"époques = {res['epochs']} | convergé (L <= {TOL:g}) = {res['converged']}")
    print(f"perte : L0 = {res['loss_history'][0]:.4f} -> L = {res['loss_history'][-1]:.3e}")
    first_ok = next((e for e, c in enumerate(res["correct_history"]) if c == N_CLASSES), None)
    print(f"10/10 motifs corrects pour la première fois à l'époque {first_ok}")

    save_history_csv(res, art / "etape3_historique.csv")
    save_predictions_csv(examples, W, b, art / "etape3_predictions.csv")
    with open(art / "learned_step3.json", "w") as f:
        json.dump({"seed": SEED, "eta": ETA, "epochs": res["epochs"],
                   "converged": res["converged"], "W": W, "b": b,
                   "loss_history": res["loss_history"],
                   "correct_history": res["correct_history"]}, f)

    print("\n*** motifs propres ***")
    for x, digit in examples:
        a = scores(x, W, b)
        print(f"chiffre {digit} -> prédit {argmax(a)} (score max {max(a):+.3f})")

    print(f"\n*** 3.6 - {NOISE_P} % de bruit, 50 variantes par chiffre ***")
    noise = etape1.load_noise(digits=tuple(range(N_CLASSES)))
    M = confusion_matrix(noise, W, b)
    save_confusion_csv(M, art / "etape3_confusion.csv")
    print("réel \\ prédit " + " ".join(f"{j:>3}" for j in range(N_CLASSES)))
    for i, row in enumerate(M):
        print(f"{i:>13} " + " ".join(f"{v:>3}" for v in row))
    print(f"taux global = {accuracy(M):.1f} % (100 x bonnes réponses / 500)")
    print("plus fortes confusions (réel -> prédit : nombre) :",
          ", ".join(f"{i}->{j}: {n}" for i, j, n in top_confusions(M)))

    plot_step3(res, M, figs / "etape3_dix_classes.png")
    print("\nFichiers écrits dans artifacts/ et figures/")


if __name__ == "__main__":
    main()
