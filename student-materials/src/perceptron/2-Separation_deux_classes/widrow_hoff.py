"""Étape 2 : on change une seule chose par rapport à l'étape 1 : la règle d'apprentissage.

Perceptron (étape 1) : correction avec e = d - ŷ   (décision 0/1)
Widrow-Hoff (étape 2) : correction avec δ = a - d   (score réel)
"""

import csv
import json
import math
import random
import sys
from pathlib import Path

# On rend l'étape 1 importable (le nom du dossier contient un tiret, donc pas d'import direct)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "1-Generalisation"))
import perceptron as etape1  # noqa: E402

ROOT = etape1.ROOT
SEED = etape1.SEED
BIAS = etape1.BIAS
ETA = etape1.ETA
ETA_SECOURS = 0.001        # essai de secours si la perte explose (énoncé)
MAX_EPOCHS = 1000
TOL = 1e-4                 # on arrête si L <= 1e-4
THRESHOLD = 0.5            # seuil de décision (cibles 0 et 1)
DIVERGENCE = 1e6           # au-delà, on considère que la perte "explose"


# calculs de base
def score(x, w, b):
    """Même score qu'à l'étape 1 : a = Σ wj xj + b."""
    return etape1.score(x, w, b)


def prediction(a, threshold=THRESHOLD):
    """ŷ = 1 si a >= 0,5, sinon 0. (Le seuil 0,5 ne remplace pas le biais b.)"""
    return 1 if a >= threshold else 0


def wh_update(x, w, b, d, eta=ETA):
    """Une mise à jour de Widrow-Hoff.
    δ = a - d ; wj <- wj - η δ xj ; b <- b - η δ
    Retourne (w', b', a, δ) sans modifier les listes d'origine."""
    a = score(x, w, b) # score réel (avant correction)
    delta = a - d  # gradient
    new_w = [wj - eta * delta * xj for wj, xj in zip(w, x)]
    new_b = b - eta * delta
    return new_w, new_b, a, delta


def loss(examples, w, b):
    """L = (1 / 2N) Σk (dk - ak)²   avec poids figés. Ici N = 2.
    (On utilise (d-a)*(d-a) plutôt que **2 : pas d'OverflowError si ça explose.)"""
    total = 0.0
    for x, d in examples:
        a = score(x, w, b)
        total += (d - a) * (d - a)
    return total / (2 * len(examples))


def count_errors(examples, w, b):
    """Nombre de mauvaises classes (avec le seuil 0,5), poids figés."""
    return sum(1 for x, d in examples if prediction(score(x, w, b)) != d)


def stability(examples, eta):
    """Contrôle de stabilité locale : η‖x̄‖² < 2 avec x̄ = [x, 1].
    ‖x̄‖² = (nombre de pixels actifs) + 1. Retourne [(‖x̄‖², η‖x̄‖², ok), ...]."""
    out = []
    for x, _ in examples:
        norm2 = sum(xj * xj for xj in x) + 1
        out.append((norm2, eta * norm2, eta * norm2 < 2))
    return out


# entraînement
def train(examples, w_init, b_init, eta=ETA, max_epochs=MAX_EPOCHS,
          tol=TOL, seed=SEED):
    """Entraînement par époques (deux motifs, ordre mélangé).
    Retourne un dictionnaire : w, b, loss_history, error_history, epochs,
    converged, diverged. loss_history[0] = avant apprentissage."""
    rng = random.Random(seed)
    w, b = list(w_init), b_init

    loss_history = [loss(examples, w, b)]
    error_history = [count_errors(examples, w, b)]
    epoch = 0
    diverged = False

    while loss_history[-1] > tol and epoch < max_epochs:
        epoch += 1
        order = examples[:]
        rng.shuffle(order)
        for x, d in order:
            w, b, _, _ = wh_update(x, w, b, d, eta)

        L = loss(examples, w, b)  # mesure à poids figés
        loss_history.append(L)
        error_history.append(count_errors(examples, w, b))

        if not math.isfinite(L) or L > DIVERGENCE:   # la perte explose
            diverged = True
            break

    return {"w": w, "b": b, "loss_history": loss_history,
            "error_history": error_history, "epochs": epoch,
            "converged": (not diverged) and loss_history[-1] <= tol,
            "diverged": diverged}


# sorties
def save_loss_csv(loss_history, error_history, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["epoch", "loss", "errors"])
        for epoch, (L, e) in enumerate(zip(loss_history, error_history)):
            wr.writerow([epoch, f"{L:.8g}", e])


def save_comparison_csv(rows, path):
    """rows : liste de (méthode, chiffre, score, décision)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["methode", "digit", "score", "decision", "seuil"])
        for methode, digit, a, y in rows:
            wr.writerow([methode, digit, f"{a:.6f}", y,
                         0 if methode == "perceptron" else THRESHOLD])


def save_noise_both_csv(res_perceptron, res_wh, path):
    """Un seul CSV long : les deux méthodes, tous les p, les deux chiffres."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["methode", "p", "digit", "n_flips", "errors", "n", "error_rate"])
        for nom, res in (("perceptron", res_perceptron), ("widrow_hoff", res_wh)):
            for p, par_chiffre in res.items():
                for d, r in par_chiffre.items():
                    wr.writerow([nom, p, d, etape1.n_flips(p), r["errors"], r["n"],
                                 f"{r['rate']:.1f}"])


def plot_step2(loss_history, res_perceptron, res_wh, path):
    """Figure à deux panneaux : perte L selon l'époque / erreur au bruit des 2 règles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.semilogy(range(len(loss_history)), loss_history, marker=".", label="Widrow-Hoff")
    ax1.axhline(TOL, color="gray", linestyle="--", label=f"seuil d'arrêt L = {TOL:g}")
    ax1.set_xlabel("Époque")
    ax1.set_ylabel("Perte L (échelle log)")
    ax1.set_title("Perte L selon l'époque")
    ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax1.legend()
    ax1.grid(alpha=0.3)

    ps = list(res_wh)
    styles = [(res_perceptron, "perceptron", "--"), (res_wh, "Widrow-Hoff", "-")]
    for res, nom, ls in styles:
        for d, color in ((0, "tab:blue"), (1, "tab:orange")):
            ax2.plot(ps, [res[p][d]["rate"] for p in ps], linestyle=ls, marker="o",
                     markersize=4, color=color, label=f"{nom} - chiffre {d}")
    ax2.set_xlabel("Bruit p (% de pixels inversés)")
    ax2.set_ylabel("Taux d'erreur (%)")
    ax2.set_title("Robustesse au bruit : deux règles (mêmes copies)")
    ax2.set_ylim(-3, 103)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# main
def main():
    art = ROOT / "artifacts"
    figs = ROOT / "figures"
    examples = etape1.load_examples()
    (x0, _), (x1, _) = examples

    # 1. Mêmes poids initiaux, même biais, même eta qu'à l'étape 1
    w_init = etape1.init_params()
    b_init = BIAS

    print("*** 2.0 - contrôle de stabilité η‖x̄‖² < 2 ***")
    for (x, d), (n2, prod, ok) in zip(examples, stability(examples, ETA)):
        print(f"motif {d} : ‖x̄‖² = {n2}  ->  η‖x̄‖² = {prod:.3f}  ({'OK' if ok else 'TROP GRAND'})")

    # 2. Petit exemple à la main (x=[1,0], w=[0.2,-0.1], b=-0.5, d=1)
    print("\n*** 2.2 - exemple à la main : perceptron vs Widrow-Hoff ***")
    xs, ws, bs, ds = [1, 0], [0.2, -0.1], -0.5, 1
    wp, bp, ep = etape1.update(xs, ws, bs, ds, ETA)
    ww, bw, a, delta = wh_update(xs, ws, bs, ds, ETA)
    print(f"score a = {a:+.3f}")
    print(f"perceptron  : e = d - ŷ = {ep:+d}      -> w = {[round(v, 4) for v in wp]}, b = {bp:+.4f}")
    print(f"Widrow-Hoff : δ = a - d = {delta:+.3f} -> w = {[round(v, 4) for v in ww]}, b = {bw:+.4f}")

    # 3. Entraînement Widrow-Hoff (avec essai de secours si ça explose)
    print("\n*** 2.3 - entraînement Widrow-Hoff ***")
    eta_used = ETA
    res = train(examples, w_init, b_init, eta=eta_used)
    if res["diverged"]:
        print(f"ATTENTION : la perte explose à η={ETA}, nouvel essai à η={ETA_SECOURS}")
        eta_used = ETA_SECOURS
        res = train(examples, w_init, b_init, eta=eta_used)
    w_wh, b_wh = res["w"], res["b"]
    print(f"η utilisé = {eta_used} | époques = {res['epochs']} | convergé = {res['converged']}")
    print(f"perte finale L = {res['loss_history'][-1]:.3e} (seuil {TOL:g})")
    if not res["converged"]:
        print(f"ATTENTION : pas de convergence (limite de {MAX_EPOCHS} époques ou divergence)")

    save_loss_csv(res["loss_history"], res["error_history"], art / "etape2_perte.csv")
    with open(art / "learned_step2.json", "w") as f:
        json.dump({"seed": SEED, "eta": eta_used, "threshold": THRESHOLD,
                   "epochs": res["epochs"], "converged": res["converged"],
                   "bias": b_wh, "weights": w_wh,
                   "loss_history": res["loss_history"]}, f)

    # 4. Perceptron de l'étape 1 (même init, même graine : résultat identique)
    w_p, b_p, hist_p, ep_p, ok_p = etape1.train(examples, w_init, b_init)
    print(f"\nperceptron (étape 1) : {ep_p} époques, convergé = {ok_p}")

    # 5. Tableau scores / décisions sur motifs propres
    rows = []
    for d, (x, _) in enumerate(examples):
        a_p = score(x, w_p, b_p)
        a_w = score(x, w_wh, b_wh)
        rows.append(("perceptron", d, a_p, etape1.decision(x, w_p, b_p)))
        rows.append(("widrow_hoff", d, a_w, prediction(a_w)))
    save_comparison_csv(rows, art / "etape2_comparaison.csv")
    print("\n*** 2.4 - motifs propres ***")
    print(f"{'méthode':<12} | {'motif':^5} | {'score a':^10} | {'décision':^8}")
    for m, d, a_, y in rows:
        print(f"{m:<12} | {d:^5d} | {a_:^+10.4f} | {y:^8d}")

    # 6. Robustesse : mêmes copies bruitées que l'étape 1, sans aucune mise à jour
    noise = etape1.load_noise()
    res_p = etape1.evaluate_noise(noise, lambda x: etape1.decision(x, w_p, b_p))
    res_w = etape1.evaluate_noise(noise, lambda x: prediction(score(x, w_wh, b_wh)))
    save_noise_both_csv(res_p, res_w, art / "etape2_bruit.csv")

    print("\n*** 2.4 - erreur au bruit (%) ***")
    print(f"{'Bruit (%)':^10} | {'perc. 0':^8} | {'perc. 1':^8} | {'WH 0':^8} | {'WH 1':^8}")
    print("-" * 52)
    for p in etape1.NOISE_LEVELS:
        print(f"{p:^10d} | {res_p[p][0]['rate']:^8.1f} | {res_p[p][1]['rate']:^8.1f} | "
              f"{res_w[p][0]['rate']:^8.1f} | {res_w[p][1]['rate']:^8.1f}")

    plot_step2(res["loss_history"], res_p, res_w, figs / "etape2_widrow_hoff.png")
    print("\nFichiers écrits dans artifacts/ et figures/")


if __name__ == "__main__":
    main()