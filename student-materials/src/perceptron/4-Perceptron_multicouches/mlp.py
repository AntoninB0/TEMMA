"""Étape 4 : perceptron multicouche 784 -> 100 -> 10 (sigmoïdes) sur MNIST.

Propagation :
    u_h = Σj W1[h][j] x_j + b1[h]     z_h = σ(u_h)        (100 neurones cachés)
    v_i = Σh W2[i][h] z_h + b2[i]     s_i = σ(v_i)        (10 sorties)
Perte d'un exemple : L = ½ Σi (d_i - s_i)²
Rétropropagation (tous les δ avec les ANCIENS poids, puis toutes les mises à jour) :
    δ_i = (s_i - d_i) s_i (1 - s_i)
    δ_h = z_h (1 - z_h) Σi W2[i][h] δ_i
    W2[i][h] -= η δ_i z_h ; b2[i] -= η δ_i ; W1[h][j] -= η δ_h x_j ; b1[h] -= η δ_h

Python pur, sans NumPy (règle du TD). Pour aller plus vite, on ne parcourt que les
pixels non nuls : un pixel nul ne change ni u_h ni W1[h][j] (x_j = 0).
"""

import csv
import json
import math
import random
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
import tools  # noqa: E402  (lecture/validation des poids INEMMLP1)

N_IN, N_HID, N_OUT = 784, 100, 10
N_PARAMS = N_HID * N_IN + N_HID + N_OUT * N_HID + N_OUT     # 79 510
MNIST_DIR = ROOT / "data" / "mnist"
TRAIN = (0, 5000)          # indices 0..4999
VALID = (5000, 6000)       # indices 5000..5999
N_TEST = 10000


# ---------------------------------------------------------------- données
def read_images(path, start=0, count=None):
    """Lit des images IDX (en-tête 16 octets, big-endian) et renvoie des listes de
    784 valeurs x_j = p_j / 255 dans [0, 1]."""
    raw = Path(path).read_bytes()
    magic, n, rows, cols = struct.unpack(">4I", raw[:16])
    if magic != 2051 or (rows, cols) != (28, 28):
        raise ValueError(f"{path}: en-tête IDX images invalide {magic, n, rows, cols}")
    count = n - start if count is None else count
    if start < 0 or start + count > n:
        raise ValueError(f"indices {start}..{start + count - 1} hors de 0..{n - 1}")
    images = []
    for r in range(start, start + count):
        off = 16 + N_IN * r                     # image r à l'octet 16 + 784 r
        images.append([p / 255.0 for p in raw[off:off + N_IN]])
    return images


def read_labels(path, start=0, count=None):
    """Lit des labels IDX (en-tête 8 octets) ; label r à l'octet 8 + r."""
    raw = Path(path).read_bytes()
    magic, n = struct.unpack(">2I", raw[:8])
    if magic != 2049:
        raise ValueError(f"{path}: en-tête IDX labels invalide")
    count = n - start if count is None else count
    labels = list(raw[8 + start:8 + start + count])
    if any(y > 9 for y in labels):
        raise ValueError("label hors de 0..9")
    return labels


def load_split(kind, start, stop, directory=MNIST_DIR):
    """kind = 'train' ou 't10k' ; renvoie (images, labels) pour start..stop-1."""
    d = Path(directory)
    images = read_images(d / f"{kind}-images-idx3-ubyte", start, stop - start)
    labels = read_labels(d / f"{kind}-labels-idx1-ubyte", start, stop - start)
    return images, labels


def one_hot(digit, n=N_OUT):
    return [1.0 if i == digit else 0.0 for i in range(n)]


# ---------------------------------------------------------------- modèle
def sigmoid(u):
    # forme stable : pas de dépassement de exp pour les grands |u|
    if u >= 0:
        return 1.0 / (1.0 + math.exp(-u))
    e = math.exp(u)
    return e / (1.0 + e)


def init_params(seed, n_in=N_IN, n_hid=N_HID, n_out=N_OUT, rng=None):
    """Poids tirés dans [-1/√n, +1/√n] (n = entrées de la couche), biais à zéro.
    Renvoie un dict {W1, b1, W2, b2} de listes Python."""
    rng = rng or random.Random(seed)
    a1, a2 = 1 / math.sqrt(n_in), 1 / math.sqrt(n_hid)
    W1 = [[rng.uniform(-a1, a1) for _ in range(n_in)] for _ in range(n_hid)]
    W2 = [[rng.uniform(-a2, a2) for _ in range(n_hid)] for _ in range(n_out)]
    return {"W1": W1, "b1": [0.0] * n_hid, "W2": W2, "b2": [0.0] * n_out}


def copy_params(p):
    return {"W1": [r[:] for r in p["W1"]], "b1": p["b1"][:],
            "W2": [r[:] for r in p["W2"]], "b2": p["b2"][:]}


def sparse(x):
    """Pixels non nuls seulement : [(j, x_j), ...]."""
    return [(j, v) for j, v in enumerate(x) if v != 0.0]


def forward(x, p, nz=None):
    """Renvoie (z, s) : activations cachées et sorties. nz = sparse(x) si déjà calculé."""
    nz = sparse(x) if nz is None else nz
    z = []
    for row, bh in zip(p["W1"], p["b1"]):
        u = bh
        for j, v in nz:
            u += row[j] * v
        z.append(sigmoid(u))
    s = [sigmoid(bi + sum(w * zh for w, zh in zip(row, z)))
         for row, bi in zip(p["W2"], p["b2"])]
    return z, s


def predict(x, p):
    """Classe = argmax des 10 sigmoïdes (plus petit indice en cas d'égalité).
    Leur somme ne vaut pas forcément 1 : ce sont des scores, pas des probabilités."""
    s = forward(x, p)[1]
    return max(range(len(s)), key=lambda i: (s[i], -i))


def example_loss(s, d):
    return 0.5 * sum((di - si) * (di - si) for di, si in zip(d, s))


def deltas(x, d, p, nz=None):
    """Propagation + rétropropagation d'un exemple, sans rien modifier.
    Renvoie (z, s, delta_out, delta_hid)."""
    z, s = forward(x, p, nz)
    d_out = [(si - di) * si * (1 - si) for si, di in zip(s, d)]
    W2 = p["W2"]
    d_hid = [zh * (1 - zh) * sum(W2[i][h] * d_out[i] for i in range(len(d_out)))
             for h, zh in enumerate(z)]
    return z, s, d_out, d_hid


def gradients(x, d, p):
    """Gradients complets ∂L/∂θ (mêmes formes que p). Sert aux vérifications."""
    z, s, d_out, d_hid = deltas(x, d, p)
    return {"W1": [[dh * xj for xj in x] for dh in d_hid], "b1": d_hid[:],
            "W2": [[di * zh for zh in z] for di in d_out], "b2": d_out[:]}


def train_step(x, d, p, eta, nz=None):
    """Une mise à jour en place. Tous les δ sont calculés AVANT de toucher aux poids
    (sinon δ_h utiliserait un W2 déjà corrigé). Renvoie la perte avant mise à jour."""
    nz = sparse(x) if nz is None else nz
    z, s, d_out, d_hid = deltas(x, d, p, nz)
    for row, di, i in zip(p["W2"], d_out, range(len(d_out))):
        g = eta * di
        for h in range(len(row)):
            row[h] -= g * z[h]
        p["b2"][i] -= g
    for h, dh in enumerate(d_hid):
        g = eta * dh
        row = p["W1"][h]
        for j, v in nz:                         # x_j = 0 : W1[h][j] inchangé
            row[j] -= g * v
        p["b1"][h] -= g
    return example_loss(s, d)


def evaluate(images, labels, p, nzs=None):
    """Perte moyenne L = (1/2N) ΣkΣi (s_ki - d_ki)² et reconnaissance (%), poids figés."""
    total, correct = 0.0, 0
    for k, (x, y) in enumerate(zip(images, labels)):
        _, s = forward(x, p, nzs[k] if nzs else None)
        total += example_loss(s, one_hot(y))
        if max(range(N_OUT), key=lambda i: (s[i], -i)) == y:
            correct += 1
    return total / len(images), 100.0 * correct / len(images)


def train(train_set, valid_set, seed, eta, epochs=5, log=print):
    """Une mise à jour par exemple, ordre mélangé à chaque époque (graine = init +
    ordre). Mesure perte/reconnaissance train et validation à chaque fin d'époque,
    sans mise à jour. Garde les poids de plus faible perte de validation."""
    rng = random.Random(seed)
    p = init_params(seed, rng=rng)
    (Xtr, Ytr), (Xva, Yva) = train_set, valid_set
    nz_tr = [sparse(x) for x in Xtr]
    nz_va = [sparse(x) for x in Xva]
    targets = [one_hot(y) for y in Ytr]

    tl, ta = evaluate(Xtr, Ytr, p, nz_tr)
    vl, va = evaluate(Xva, Yva, p, nz_va)
    history = [dict(epoch=0, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va, seconds=0.0)]
    log(f"[seed {seed} η={eta}] époque 0 : train L={tl:.4f} {ta:.1f}% | val L={vl:.4f} {va:.1f}%")
    best, best_epoch, best_loss = copy_params(p), 0, vl

    order = list(range(len(Xtr)))
    for epoch in range(1, epochs + 1):
        rng.shuffle(order)
        t0 = time.perf_counter()
        for k in order:
            train_step(Xtr[k], targets[k], p, eta, nz_tr[k])
        seconds = time.perf_counter() - t0
        tl, ta = evaluate(Xtr, Ytr, p, nz_tr)
        vl, va = evaluate(Xva, Yva, p, nz_va)
        history.append(dict(epoch=epoch, train_loss=tl, train_acc=ta,
                            val_loss=vl, val_acc=va, seconds=seconds))
        log(f"[seed {seed} η={eta}] époque {epoch} ({seconds:.1f} s) : train L={tl:.4f} "
            f"{ta:.1f}% | val L={vl:.4f} {va:.1f}%")
        if vl < best_loss:
            best, best_epoch, best_loss = copy_params(p), epoch, vl
    return {"params": best, "best_epoch": best_epoch, "history": history,
            "seed": seed, "eta": eta}


# ---------------------------------------------------------------- poids
def flatten(p):
    """Ordre INEMMLP1 : W1 par lignes, b1, W2 par lignes, b2."""
    return ([w for r in p["W1"] for w in r] + p["b1"] +
            [w for r in p["W2"] for w in r] + p["b2"])


def unflatten(theta, n_in=N_IN, n_hid=N_HID, n_out=N_OUT):
    if len(theta) != n_hid * n_in + n_hid + n_out * n_hid + n_out:
        raise ValueError("nombre de paramètres incorrect")
    k = 0
    W1 = [list(theta[k + h * n_in:k + (h + 1) * n_in]) for h in range(n_hid)]; k += n_hid * n_in
    b1 = list(theta[k:k + n_hid]); k += n_hid
    W2 = [list(theta[k + i * n_hid:k + (i + 1) * n_hid]) for i in range(n_out)]; k += n_out * n_hid
    b2 = list(theta[k:k + n_out])
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def save_weights(p, path):
    """Format INEMMLP1 : 'INEMMLP1', 3 × uint32 LE (784,100,10), 79 510 float32 LE."""
    theta = flatten(p)
    data = b"INEMMLP1" + struct.pack("<3I", N_IN, N_HID, N_OUT) + struct.pack(f"<{len(theta)}f", *theta)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(data)
    return len(data)


def load_weights(path):
    return unflatten(tools.read_weights(path))       # validation par l'outil fourni


def golden_ok(out, ref):
    """Tolérance imposée : |sortie - référence| <= 1e-5 + 1e-4 |référence|."""
    return abs(out - ref) <= 1e-5 + 1e-4 * abs(ref)


# ---------------------------------------------------------------- sorties
def save_history_csv(runs, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "eta", "epoch", "train_loss", "train_acc", "val_loss", "val_acc",
                    "train_seconds", "selected"])
        for r in runs:
            for h in r["history"]:
                w.writerow([r["seed"], r["eta"], h["epoch"], f"{h['train_loss']:.6f}",
                            f"{h['train_acc']:.2f}", f"{h['val_loss']:.6f}", f"{h['val_acc']:.2f}",
                            f"{h['seconds']:.2f}", int(h["epoch"] == r["best_epoch"])])


def plot_losses(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for r, c in zip(runs, ["tab:gray", "tab:blue", "tab:orange", "tab:green"]):
        ep = [h["epoch"] for h in r["history"]]
        lab = f"graine {r['seed']}, η={r['eta']}"
        ax1.plot(ep, [h["train_loss"] for h in r["history"]], "-o", color=c, ms=3, label=f"train – {lab}")
        ax1.plot(ep, [h["val_loss"] for h in r["history"]], "--s", color=c, ms=3, label=f"val – {lab}")
        ax2.plot(ep, [h["val_acc"] for h in r["history"]], "--s", color=c, ms=3, label=f"val – {lab}")
        ax2.plot(ep, [h["train_acc"] for h in r["history"]], "-o", color=c, ms=3, alpha=0.6)
    ax1.set(xlabel="Époque", ylabel="Perte L = (1/2N) ΣΣ (s−d)²", title="Pertes train (—) / validation (--)")
    ax2.set(xlabel="Époque", ylabel="Reconnaissance (%)", title="Reconnaissance train (—) / validation (--)")
    ax2.set_ylim(0, 100)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax1.legend(fontsize=7)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_images(images, titles, path, suptitle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=(1.6 * n, 2.1))
    axes = [axes] if n == 1 else axes
    for ax, x, t in zip(axes, images, titles):
        ax.imshow([x[r * 28:(r + 1) * 28] for r in range(28)], cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- main
def _run(args):
    seed, eta, epochs = args
    tr = load_split("train", *TRAIN)
    va = load_split("train", *VALID)
    return train(tr, va, seed, eta, epochs, log=lambda m: print(m, flush=True))


def main():
    import hashlib
    from multiprocessing import Pool
    art, figs = ROOT / "artifacts", ROOT / "figures"
    cfg = json.loads((ROOT / "configs" / "protocol.json").read_text())

    # 1. Une image, son label, les dimensions
    raw = (MNIST_DIR / "train-images-idx3-ubyte").read_bytes()
    print("en-tête train images :", struct.unpack(">4I", raw[:16]), "| octets :", len(raw))
    x0, y0 = load_split("train", 0, 1)
    print(f"image 0 : {len(x0[0])} pixels, min {min(x0[0])}, max {max(x0[0])}, label {y0[0]}")
    plot_images(x0, [f"label {y0[0]}"], figs / "etape4_mnist_image0.png", "MNIST train, indice 0")

    # 2. Premier essai (η=0,01, graine 42) puis campagne commune (η=0,3, graines 42-44)
    jobs = [(42, cfg["eta_baseline"], cfg["epochs"])] + \
           [(s, 0.3, cfg["epochs"]) for s in cfg["training_seeds"]]
    with Pool(len(jobs)) as pool:
        runs = pool.map(_run, jobs)
    save_history_csv(runs, art / "etape4_historique.csv")
    plot_losses(runs, figs / "etape4_pertes.png")

    # 3. Export + relecture des poids sélectionnés (sur la validation)
    manifest = {}
    for r in runs:
        name = f"etape4_seed{r['seed']}_eta{r['eta']}.bin"
        save_weights(r["params"], art / name)
        back = load_weights(art / name)
        x = load_split("train", 5000, 5001)[0][0]
        diff = max(abs(a - b) for a, b in zip(forward(x, r["params"])[1], forward(x, back)[1]))
        manifest[name] = {"seed": r["seed"], "eta": r["eta"], "selected_epoch": r["best_epoch"],
                          "sha256": hashlib.sha256((art / name).read_bytes()).hexdigest(),
                          "max_output_diff_after_float32_reload": diff}
        print(f"{name} : époque {r['best_epoch']}, écart max après relecture float32 = {diff:.2e}")
    (art / "etape4_poids.json").write_text(json.dumps(manifest, indent=2))

    # 4. Test : une seule évaluation des poids gelés de la campagne η=0,3
    Xte, Yte = load_split("t10k", 0, N_TEST)
    rows, per_digit = [], {}
    for r in runs[1:]:
        p = load_weights(art / f"etape4_seed{r['seed']}_eta{r['eta']}.bin")
        preds = [predict(x, p) for x in Xte]
        L = sum(example_loss(forward(x, p)[1], one_hot(y)) for x, y in zip(Xte, Yte)) / N_TEST
        acc = 100.0 * sum(a == b for a, b in zip(preds, Yte)) / N_TEST
        rows.append([r["seed"], r["eta"], r["best_epoch"], f"{L:.6f}", f"{acc:.2f}", N_TEST])
        per_digit[r["seed"]] = [100.0 * sum(1 for a, b in zip(preds, Yte) if b == c and a == c) /
                                Yte.count(c) for c in range(10)]
        if r["seed"] == 42:
            preds42 = preds
        print(f"TEST graine {r['seed']} : reconnaissance {acc:.2f} % (N={N_TEST}), L={L:.4f}")
    with open(art / "etape4_test.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "eta", "selected_epoch", "test_loss", "test_acc", "n"])
        w.writerows(rows)
    with open(art / "etape4_test_par_chiffre.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed"] + [f"acc_{c}" for c in range(10)] + ["n_par_chiffre"])
        for s, accs in per_digit.items():
            w.writerow([s] + [f"{a:.1f}" for a in accs] + ["/".join(str(Yte.count(c)) for c in range(10))])

    # 5. Dix exemples réel / prédit (graine 42, 10 premières images de test)
    with open(art / "etape4_exemples.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_index", "reel", "predit"])
        w.writerows([k, Yte[k], preds42[k]] for k in range(10))
    plot_images(Xte[:10], [f"réel {Yte[k]} / prédit {preds42[k]}" for k in range(10)],
                figs / "etape4_exemples.png", "Test t10k 0–9, graine 42, η=0,3")
    print("\nFichiers écrits dans artifacts/ et figures/")


if __name__ == "__main__":
    main()
