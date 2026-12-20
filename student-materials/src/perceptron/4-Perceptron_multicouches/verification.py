"""Étape 4 : vérifications avant l'entraînement.

1. Trace du petit réseau 2 -> 2 -> 2 de toy_case.json (à comparer au calcul papier).
2. Gradients analytiques (notre rétropropagation) contre différences finies
   (gradient_check.py fourni).
3. Exercice debug_update.py : la mise à jour fournie oublie les deux derniers
   paramètres. Le banc le montre ; update_corrige() le corrige.
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import mlp  # noqa: E402
import debug_update  # noqa: E402  (exercice fourni, volontairement faux)
from gradient_check import check_gradient, gradients_from_step  # noqa: E402

TOY = json.loads((ROOT / "toy_case.json").read_text())
NAMES = ["W1[0][0]", "W1[0][1]", "W1[1][0]", "W1[1][1]", "b1[0]", "b1[1]",
         "W2[0][0]", "W2[0][1]", "W2[1][0]", "W2[1][1]", "b2[0]", "b2[1]"]


def toy_loss(theta, x=TOY["inputs"], d=TOY["target"]):
    """Perte d'un exemple L = ½ Σ (d - s)² pour le réseau 2->2->2 de paramètres theta."""
    return mlp.example_loss(mlp.forward(x, mlp.unflatten(theta, 2, 2, 2))[1], d)


def toy_gradient(theta, x=TOY["inputs"], d=TOY["target"]):
    """Notre rétropropagation, aplatie dans l'ordre de toy_case.json."""
    return mlp.flatten(mlp.gradients(x, d, mlp.unflatten(theta, 2, 2, 2)))


def update_corrige(theta, gradient, eta):
    """Version corrigée de debug_update.update : TOUS les paramètres, b2 compris."""
    return [t - eta * g for t, g in zip(theta, gradient)]


def check_update(update_fn, theta=TOY["parameters"], eta=0.01):
    """Banc fourni : gradient « vu » à travers la mise à jour, contre différences finies."""
    step = lambda th, e: update_fn(th, toy_gradient(th), e)
    return check_gradient(theta, toy_loss, lambda th: gradients_from_step(th, step, eta))


def trace(theta=TOY["parameters"], eta=0.01):
    """Toutes les valeurs intermédiaires du calcul 2->2->2, pour le papier."""
    x, d = TOY["inputs"], TOY["target"]
    p = mlp.unflatten(theta, 2, 2, 2)
    u = [b + sum(w * xj for w, xj in zip(r, x)) for r, b in zip(p["W1"], p["b1"])]
    z, s, d_out, d_hid = mlp.deltas(x, d, p)
    v = [b + sum(w * zh for w, zh in zip(r, z)) for r, b in zip(p["W2"], p["b2"])]
    new = update_corrige(theta, toy_gradient(theta), eta)
    return {"x": x, "d": d, "u": u, "z": z, "v": v, "s": s, "L": toy_loss(theta),
            "delta_out": d_out, "delta_hid": d_hid, "gradient": toy_gradient(theta),
            "eta": eta, "theta_after": new, "L_after": toy_loss(new)}


def main():
    art = ROOT / "artifacts"
    t = trace()
    f4 = lambda vals: "[" + ", ".join(f"{v:+.6f}" for v in vals) + "]"
    lines = [
        "Réseau 2 -> 2 -> 2 (toy_case.json), sigmoïdes, L = ½ Σ (d - s)²",
        f"x = {t['x']}   d = {t['d']}",
        f"u (cachée)  = W1 x + b1            = {f4(t['u'])}",
        f"z = σ(u)                           = {f4(t['z'])}",
        f"v (sortie)  = W2 z + b2            = {f4(t['v'])}",
        f"s = σ(v)                           = {f4(t['s'])}",
        f"L                                  = {t['L']:.6f}",
        f"δ_sortie = (s - d) s (1 - s)       = {f4(t['delta_out'])}",
        f"δ_cachée = z (1 - z) Σ W2 δ_sortie = {f4(t['delta_hid'])}",
        "",
        f"{'paramètre':<10} {'avant':>10} {'gradient':>11} {'après (η=' + str(t['eta']) + ')':>16}",
    ]
    for n, a, g, b in zip(NAMES, TOY["parameters"], t["gradient"], t["theta_after"]):
        lines.append(f"{n:<10} {a:>+10.4f} {g + 0.0:>+11.6f} {b:>+16.6f}")   # + 0.0 : pas de « -0 »
    lines.append(f"\nL après une mise à jour = {t['L_after']:.6f} (avant {t['L']:.6f}) : la perte baisse.")
    text = "\n".join(lines)
    print(text)
    (art / "etape4_trace_2_2_2.txt").write_text(text + "\n")

    print("\n*** gradient : rétropropagation contre différences finies ***")
    rows = check_gradient(TOY["parameters"], toy_loss, toy_gradient)
    print(f"{sum(r['passed'] for r in rows)}/12 paramètres dans la tolérance")

    print("\n*** exercice debug_update.py ***")
    buggy = check_update(debug_update.update)
    fixed = check_update(update_corrige)
    for r in buggy:
        if not r["passed"]:
            print(f"ÉCHEC {NAMES[r['index']]} : vu à travers la mise à jour {r['analytical']:+.6f}, "
                  f"numérique {r['numerical']:+.6f}")
    print(f"version fournie : {sum(r['passed'] for r in buggy)}/12 ; "
          f"version corrigée : {sum(r['passed'] for r in fixed)}/12")

    with open(art / "etape4_gradient_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["parametre", "analytique", "numerique", "erreur", "tolerance", "ok",
                    "debug_update_vu", "debug_update_ok", "corrige_vu", "corrige_ok"])
        for n, r, b, c in zip(NAMES, rows, buggy, fixed):
            w.writerow([n, f"{r['analytical']:.10f}", f"{r['numerical']:.10f}", f"{r['error']:.2e}",
                        f"{r['tolerance']:.2e}", int(r["passed"]), f"{b['analytical']:.10f}",
                        int(b["passed"]), f"{c['analytical']:.10f}", int(c["passed"])])
    print("\nFichiers écrits dans artifacts/")


if __name__ == "__main__":
    main()
