# Recherche : comparer, tracer, conclure.

# Lit artifacts/quantification.csv (seed,bits,scale_mode,acc_clean,acc_noisy,n), compare chaque
# précision au FP32 de la même graine et de la même condition, applique le seuil de
# dégradation (perte d'au moins 1 point), écrit artifacts/quantification_ecarts.csv,
# trace figures/quantification.png et affiche les constats à reprendre dans la conclusion.

import csv
import sys
import matplotlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEUIL = 1.0                       # points de reconnaissance (énoncé)
CONDITIONS = ("clean", "noisy")
NOMS = {"clean": "propres", "noisy": "bruitées"}


# Lecture
def lire(chemin):
    rows = []
    with open(chemin, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({"seed": int(r["seed"]), "bits": int(r["bits"]), "mode": r["scale_mode"],
                         "clean": float(r["acc_clean"]), "noisy": float(r["acc_noisy"]),
                         "n": int(r["n"])})
    return rows


def verifier(rows):
    """Contrôles avant d'analyser : une référence FP32 par graine, même n partout."""
    seeds = sorted({r["seed"] for r in rows})
    for s in seeds:
        if sum(1 for r in rows if r["seed"] == s and r["bits"] == 32) != 1:
            raise ValueError(f"graine {s} : il faut exactement une référence 32 bits")
    ns = {r["n"] for r in rows}
    if len(ns) != 1:
        raise ValueError(f"n différent selon les lignes : {sorted(ns)}")
    return seeds, ns.pop()


# Comparaison
def ecarts(rows):
    """Une ligne par (graine, bits, échelle, condition) : écart = acc - acc FP32 (même graine, même condition)."""
    ref = {r["seed"]: r for r in rows if r["bits"] == 32}
    out = []
    for r in rows:
        if r["bits"] == 32:
            continue
        for c in CONDITIONS:
            e = round(r[c] - ref[r["seed"]][c], 2)
            out.append({"seed": r["seed"], "bits": r["bits"], "mode": r["mode"], "cond": c,
                        "acc": r[c], "ref": ref[r["seed"]][c], "ecart": e,
                        "franchit": e <= -SEUIL})
    return out


def premier_niveau(ec):
    """Premier niveau, dans l'ordre 8, 4, 2, où au moins un cas franchit le seuil (ou None)."""
    for b in sorted({e["bits"] for e in ec}, reverse=True):
        if any(e["franchit"] for e in ec if e["bits"] == b):
            return b
    return None


def non_monotones(ec):
    """Cas où MOINS de bits donne une meilleure reconnaissance que PLUS de bits."""
    res = []
    cles = {(e["seed"], e["mode"], e["cond"]) for e in ec}
    for s, m, c in sorted(cles):
        pts = sorted(((e["bits"], e["acc"]) for e in ec
                      if (e["seed"], e["mode"], e["cond"]) == (s, m, c)), reverse=True)
        for (b1, a1), (b2, a2) in zip(pts, pts[1:]):
            if a2 > a1:
                res.append((s, m, c, b1, a1, b2, a2))
    return res


def ecrire_ecarts(ec, chemin):
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    with open(chemin, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "bits", "scale_mode", "condition", "acc", "acc_fp32", "ecart", "franchit_seuil"])
        for e in ec:
            w.writerow([e["seed"], e["bits"], e["mode"], e["cond"], e["acc"], e["ref"],
                        e["ecart"], int(e["franchit"])])


# Constats
def constats(rows):
    seeds, n = verifier(rows)
    ec = ecarts(rows)
    L = [f"{len(seeds)} graines, n = {n} images par condition, seuil = perte d'au moins {SEUIL:g} point.", ""]
    for b in sorted({e["bits"] for e in ec}, reverse=True):
        cas = [e for e in ec if e["bits"] == b]
        nf = sum(e["franchit"] for e in cas)
        L.append(f"{b} bits : {nf}/{len(cas)} cas franchissent le seuil "
                 f"(écart min {min(e['ecart'] for e in cas):+.2f}, max {max(e['ecart'] for e in cas):+.2f} pt).")
        for c in CONDITIONS:
            for m in sorted({e["mode"] for e in cas}):
                sous = [e for e in cas if e["cond"] == c and e["mode"] == m]
                L.append(f"    {NOMS[c]:<9} échelle {m:<6} : {sum(e['franchit'] for e in sous)}/{len(sous)} "
                         f"(écarts {', '.join(f'{e['ecart']:+.2f}' for e in sous)})")
    pn = premier_niveau(ec)
    L += ["", "Premier niveau testé qui franchit le seuil : "
          + (f"{pn} bits" if pn else "aucun (8, 4 et 2 bits restent sous le seuil)")]
    if pn:
        cas = [e for e in ec if e["bits"] == pn]
        L.append(f"  Mais seulement {sum(e['franchit'] for e in cas)} cas sur {len(cas)} à ce niveau : "
                 "préciser lesquels dans la conclusion.")
    fav = sum(1 for e in ec if e["ecart"] > 0)
    nul = sum(1 for e in ec if e["ecart"] == 0)
    L.append(f"Écarts favorables (mieux que FP32) : {fav} ; nuls : {nul} ; défavorables : {len(ec) - fav - nul}.")
    nm = non_monotones(ec)
    L.append(f"Cas non monotones (moins de bits, meilleur résultat) : {len(nm)}")
    for s, m, c, b1, a1, b2, a2 in nm:
        L.append(f"    graine {s}, échelle {m}, {NOMS[c]} : {b2} bits ({a2:.2f} %) > {b1} bits ({a1:.2f} %)")
    return "\n".join(L), ec


# Figure
def tracer(rows, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = {r["seed"]: r for r in rows if r["bits"] == 32}
    niveaux = [32, 8, 4, 2]
    couleur = {"global": "tab:blue", "layer": "tab:orange"}
    marque = dict(zip(sorted(ref), ("o", "s", "^")))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, c in zip(axes, CONDITIONS):
        for mode in couleur:
            for seed in sorted(ref):
                ys = [ref[seed][c]] + [next(r[c] for r in rows if r["seed"] == seed and
                                            r["bits"] == b and r["mode"] == mode) for b in niveaux[1:]]
                ax.plot(range(4), ys, marque[seed] + "-", color=couleur[mode], alpha=.8, lw=1.3,
                        label=f"échelle {mode}, graine {seed}")
        moy = sum(ref[s][c] for s in ref) / len(ref)
        ax.axhline(moy - SEUIL, ls="--", color="gray", lw=1, label=f"FP32 moyen − {SEUIL:g} pt")
        ax.set_xticks(range(4)); ax.set_xticklabels(niveaux)
        ax.set_xlabel("Bits par poids (32 = référence)")
        ax.set_title(f"Images {NOMS[c]}"); ax.grid(alpha=.3)
    axes[0].set_ylabel("Reconnaissance sur le test (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=7, frameon=False)
    fig.suptitle("Reconnaissance MNIST selon la précision des poids", fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    Path(chemin).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(chemin, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "artifacts" / "quantification.csv"
    rows = lire(src)
    texte, ec = constats(rows)
    print(texte)
    ecrire_ecarts(ec, ROOT / "artifacts" / "quantification_ecarts.csv")
    tracer(rows, ROOT / "figures" / "quantification.png")
    print("\nÉcrit : artifacts/quantification_ecarts.csv, figures/quantification.png")