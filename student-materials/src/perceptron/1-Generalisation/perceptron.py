"""Étape 1 : un neurone (perceptron) distingue les chiffres 0 et 1,
puis on teste sa résistance au bruit.
"""

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

N = 48              # 8 lignes x 6 colonnes
SEED = 42           # graine pour l'aléatoire
BIAS = -0.5         # biais de l'énoncé
ETA = 0.01          # pas de l'énoncé
MAX_EPOCHS = 1000   # limite de l'énoncé
NOISE_LEVELS = range(0, 101, 10)   # p = 0, 10, ..., 100 %


# Q1.a
def read_pattern(path, show=False):
    lines = Path(path).read_text().splitlines()

    # Si le fichier ne contient pas le bon nombre de lignes
    if len(lines) != 9:
        raise ValueError(f"{path}: 9 lignes attendues, {len(lines)} trouvées")
    rows, label = lines[:8], lines[8].strip()
    for r in rows:
        # Si les lignes n'ont pas les bons caractères
        if len(r) != 6 or set(r) - {".", "*"}:
            raise ValueError(f"{path}: ligne invalide {r!r}")

    # Si la classe n'est pas 0 ou 1
    if label not in ("0", "1"):
        raise ValueError(f"{path}: classe invalide {label!r} (0 ou 1 attendu)")

    # transformation des caractères en nombres (le perceptron ne lit que 0 ou 1)
    x = [1 if c == "*" else 0 for r in rows for c in r]

    if show:
        # un saut de ligne tous les 6 caractères
        print("\n".join("".join(map(str, x[i:i + 6])) for i in range(0, 48, 6)))
    return x, int(label)


def load_examples(pattern_dir=None):
    """Charge zero.txt et un.txt -> [(x0, 0), (x1, 1)]."""
    pattern_dir = Path(pattern_dir) if pattern_dir else ROOT / "patterns"
    return [read_pattern(pattern_dir / "zero.txt"),
            read_pattern(pattern_dir / "un.txt")]


# Q1.b
def init_params(seed=SEED):
    # Fixer la graine pour la reproductibilité
    rng = random.Random(seed)
    # 48 poids tirés uniformément dans [-0.1, 0.1]
    return [rng.uniform(-0.1, 0.1) for _ in range(N)]


def score(values, weights, bias):
    # a = Somme(poids * valeurs) + biais
    return bias + sum(wj * xj for wj, xj in zip(weights, values))


# Q1.c
def decision(x, weights, bias):
    # ŷ = 1 si a >= 0, sinon 0
    return 1 if score(x, weights, bias) >= 0 else 0


# Q1.d
def update(x, weights, bias, d, eta=ETA):
    # Retourne (weights', bias', e) sans modifier les listes d'origine.
    e = d - decision(x, weights, bias)
    g = [-e * xj for xj in x]
    g_bias = -e
    new_weights = [wj - eta * gj for wj, gj in zip(weights, g)]
    new_bias = bias - eta * g_bias
    return new_weights, new_bias, e


# Q2
def learning_stage(x, d, w, b, eta):
    #Même chose que update(), mais détaillée pas à pas (et qui renvoie aussi le score a et la prédiction ŷ).
    w = list(w)  # copie : on ne modifie pas la liste de l'appelant

    # calcul du score
    a = b
    for j in range(len(x)):
        a += w[j] * x[j]

    # prédiction
    y_hat = 1 if a >= 0 else 0

    # erreur
    e = d - y_hat

    # correction du biais
    g_b = -e
    b = b - eta * g_b

    # correction des poids
    for j in range(len(w)):
        g_j = -e * x[j]
        w[j] = w[j] - eta * g_j

    return w, b, a, y_hat, e


# Q3
def count_errors(examples, w, b):
    #Compte les erreurs de classification, sans rien modifier.
    errors = 0
    for x, d in examples:
        if decision(x, w, b) != d:
            errors += 1
    return errors


def train(examples, w_init, b_init, eta=ETA, max_epochs=MAX_EPOCHS, seed=SEED):
    rng = random.Random(seed)  # générateur dédié au mélange
    w, b = list(w_init), b_init # copie : on garde l'initial intact

    history = [count_errors(examples, w, b)]   # history[0] = avant apprentissage
    epoch = 0

    while history[-1] != 0 and epoch < max_epochs:
        epoch += 1

        order = examples[:] # copie de la liste
        rng.shuffle(order)  # on mélange la copie

        for x, d in order:   # une présentation par motif
            w, b, e = update(x, w, b, d, eta)

        history.append(count_errors(examples, w, b))   # mesure à poids figés

    converged = (history[-1] == 0)
    if not converged:
        print(f"ATTENTION : limite de {max_epochs} époques atteinte, "
              f"{history[-1]} erreur(s) restante(s)")
    return w, b, history, epoch, converged


# Q4
def load_noise(path=None, digits=(0, 1)):
    """Lit noise.csv (copies bruitées FOURNIES, graine 2026) et ne garde que
    les chiffres demandés. Retourne {(chiffre, p): [pixels, ...]}.
    Ce sont exactement les mêmes copies pour l'étape 1 et l'étape 2."""
    path = Path(path) if path else ROOT / "noise.csv"
    copies = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            digit = int(row["digit"])
            if digit not in digits:
                continue
            pixels = [int(c) for c in row["pixels"]]
            if len(pixels) != N:
                raise ValueError(f"{path}: {len(pixels)} pixels au lieu de {N}")
            copies.setdefault((digit, int(row["p"])), []).append(pixels)
    return copies


def n_flips(p):
    """Nombre de pixels inversés pour p % : arrondi au plus proche, .5 vers le haut
    (même formule que tools.py)."""
    return (48 * p + 50) // 100


def evaluate_noise(noise, classify, digits=(0, 1)):
    """Teste un classifieur SANS apprendre.
    - noise : sortie de load_noise
    - classify : fonction x -> classe prédite
    Retourne results[p][chiffre] = {"errors", "n", "rate"} ; rate en % =
    100 * mauvaises réponses / nombre d'essais."""
    results = {}
    for p in NOISE_LEVELS:
        results[p] = {}
        for d in digits:
            essais = noise[(d, p)]
            errors = sum(1 for x in essais if classify(x) != d)
            results[p][d] = {"errors": errors, "n": len(essais),
                             "rate": 100.0 * errors / len(essais)}
    return results


def save_noise_csv(results, path, extra=None):
    """Écrit les résultats en CSV (une ligne par (p, chiffre)).
    extra : dict de colonnes constantes ajoutées au début (ex. {"methode": "perceptron"})."""
    extra = extra or {}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(extra) + ["p", "digit", "n_flips", "errors", "n", "error_rate"])
        for p, par_chiffre in results.items():
            for d, r in par_chiffre.items():
                w.writerow(list(extra.values()) +
                           [p, d, n_flips(p), r["errors"], r["n"], f"{r['rate']:.1f}"])


def save_history_csv(history, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "errors"])
        for epoch, e in enumerate(history):
            w.writerow([epoch, e])


def plot_step1(history, results, path):
    """Figure à deux panneaux : erreurs selon l'époque / taux d'erreur selon le bruit."""
    import matplotlib
    matplotlib.use("Agg")  # pas besoin d'écran
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.step(range(len(history)), history, where="post", marker="o")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Erreurs sur les 2 motifs propres")
    ax1.set_title("Apprentissage du perceptron")
    ax1.set_yticks(range(0, max(history) + 1))
    ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))  # époques entières
    ax1.grid(alpha=0.3)

    ps = list(results)
    for d, nom in ((0, "chiffre 0"), (1, "chiffre 1")):
        ax2.plot(ps, [results[p][d]["rate"] for p in ps], marker="o", label=nom)
    ax2.set_xlabel("Bruit p (% de pixels inversés)")
    ax2.set_ylabel("Taux d'erreur (%)")
    ax2.set_title("Robustesse au bruit (50 copies / point)")
    ax2.set_ylim(-3, 103)
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# main
def main():
    art = ROOT / "artifacts"
    figs = ROOT / "figures"

    print("*** 1.a ***")
    examples = load_examples()
    (x0, d0), (x1, d1) = examples
    read_pattern(ROOT / "patterns" / "zero.txt", show=True)
    print("classe zero :", d0, "| classe un :", d1)

    print("*** 1.b ***")
    weights = init_params()
    bias = BIAS
    print("poids =", weights)
    print("score de zero =", score(x0, weights, bias))

    print("*** 1.c ***")
    print("décision sur zero :", decision(x0, weights, bias))
    print("décision sur un   :", decision(x1, weights, bias))

    print("*** 1.d ***")
    w_tmp, b_tmp = weights, bias
    for x, d in examples:
        a = score(x, w_tmp, b_tmp)
        y = decision(x, w_tmp, b_tmp)
        w_tmp, b_tmp, e = update(x, w_tmp, b_tmp, d)
        print(f"d={d}  a={a:+.4f}  ŷ={y}  e={e:+d}  biais={b_tmp:+.3f}")

    print("*** 1.3 - apprentissage ***")
    w_init = init_params()             # mêmes poids qu'avant grâce à la graine 42
    b_init = BIAS
    print("erreurs avant apprentissage :", count_errors(examples, w_init, b_init))
    w_learned, b_learned, history, n_epochs, ok = train(examples, w_init, b_init)
    print("époques :", n_epochs, "| convergé :", ok)
    print("erreurs par époque :", history)

    # Sauvegarde graine + poids appris
    art.mkdir(exist_ok=True)
    with open(art / "learned_step1.json", "w") as f:
        json.dump({"seed": SEED, "eta": ETA, "epochs": n_epochs, "converged": ok,
                   "bias": b_learned, "weights": w_learned, "history": history}, f)
    save_history_csv(history, art / "etape1_historique.csv")

    print("*** 1.4 - test de robustesse au bruit ***")
    noise = load_noise()
    results = evaluate_noise(noise, lambda x: decision(x, w_learned, b_learned))
    save_noise_csv(results, art / "etape1_bruit.csv")

    print(f"{'Bruit (%)':^10} | {'Erreur chiffre 0 (%)':^20} | {'Erreur chiffre 1 (%)':^20}")
    print("-" * 56)
    for p, res in results.items():
        print(f"{p:^10d} | {res[0]['rate']:^20.1f} | {res[1]['rate']:^20.1f}")

    plot_step1(history, results, figs / "etape1_generalisation.png")
    print("\nFichiers écrits dans artifacts/ et figures/")


if __name__ == "__main__":
    main()