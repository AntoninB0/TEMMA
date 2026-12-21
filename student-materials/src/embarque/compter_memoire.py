# On souhaite compter les paramètres et la mémoire du réseau 784 -> 100 -> 10.

# Tout est calculé à la main sans bibliothèque. Seule la taille du
# fichier de poids, si on le fournit, est une mesure (on lit sa taille réelle).

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Architecture du réseau (étape 4 de l'énoncé)
N_IN, N_HID, N_OUT = 784, 100, 10

# Tailles d'un nombre, en octets
FLOAT32 = 4   # 32 bits = 4 octets
INT8 = 1      # 8 bits  = 1 octet

# Capacités hypothétiques du RP2040 (documentation, pas une mesure)
KIO = 1024
SRAM = 264 * KIO            # 270 336 octets
FLASH = 2 * KIO * KIO       # 2 097 152 octets

# En-tête du fichier de poids : 8 octets ASCII + 3 entiers uint32 (README)
ENTETE_FICHIER = 8 + 3 * 4  # 20 octets


def compter():
    # Retourne la liste de lignes (element, calcul, valeur, unite, statut, hypothese)
    w1 = N_HID * N_IN                 # 100 x 784
    w2 = N_OUT * N_HID                # 10 x 100
    w = w1 + w2
    b = N_HID + N_OUT
    total = w + b

    tampons = (N_IN + N_HID + N_OUT) * FLOAT32

    q_matrices = w * INT8
    q_biais = b * FLOAT32
    echelle_globale = 1 * FLOAT32
    echelles_couche = 2 * FLOAT32
    q_global = q_matrices + q_biais + echelle_globale
    q_couche = q_matrices + q_biais + echelles_couche

    c = "calculé"
    L = []

    def add(elem, calcul, val, unite, statut, hyp=""):
        L.append((elem, calcul, val, unite, statut, hyp))

    add("W1", f"{N_HID} x {N_IN}", w1, "paramètres", c)
    add("W2", f"{N_OUT} x {N_HID}", w2, "paramètres", c)
    add("Matrices W", "W1 + W2", w, "paramètres", c)
    add("Biais b1 + b2", f"{N_HID} + {N_OUT}", b, "paramètres", c)
    add("Total paramètres", "W + b", total, "paramètres", c)

    add("Tout en float32", f"{total} x {FLOAT32}", total * FLOAT32, "octets", c,
        "1 float32 = 4 octets")
    add("Tout en int8 (hypothétique)", f"{total} x {INT8}", total * INT8, "octets", c,
        "cas théorique, non utilisé dans l'expérience")
    add("Matrices en int8", f"{w} x {INT8}", q_matrices, "octets", c,
        "payload des matrices quantifiées")
    add("Biais restent en float32", f"{b} x {FLOAT32}", q_biais, "octets", c)
    add("Échelle globale", f"1 x {FLOAT32}", echelle_globale, "octets", c,
        "1 échelle float32 pour W1 et W2")
    add("Échelles par couche", f"2 x {FLOAT32}", echelles_couche, "octets", c,
        "1 échelle float32 par couche")
    add("Total quantifié (échelle globale)", "matrices + biais + échelle", q_global, "octets", c)
    add("Total quantifié (échelles par couche)", "matrices + biais + échelles", q_couche, "octets", c)

    add("Tampons d'inférence", f"({N_IN}+{N_HID}+{N_OUT}) x {FLOAT32}", tampons, "octets", c,
        "entrées + activations cachées + sorties en float32 ; potentiel accumulé "
        "dans un scalaire ; pile, code, runtime et système en plus")

    # Placements sur RP2040 (SRAM / Flash)
    hyp = "capacités RP2040 de la documentation (264 Kio SRAM, 2 Mio Flash), non mesurées"
    f32 = total * FLOAT32
    add("SRAM RP2040", "264 x 1024", SRAM, "octets", c, hyp)
    add("Flash RP2040", "2 x 1024 x 1024", FLASH, "octets", c, hyp)
    add("float32 en Flash : part de la Flash", f"{f32} / {FLASH}", round(100 * f32 / FLASH, 1), "%", c,
        "poids lus depuis la Flash ; tampons en RAM")
    add("float32 en Flash : part de la SRAM (tampons)", f"{tampons} / {SRAM}",
        round(100 * tampons / SRAM, 1), "%", c)
    add("float32 copiés en RAM : part de la SRAM", f"({f32}+{tampons}) / {SRAM}",
        round(100 * (f32 + tampons) / SRAM, 1), "%", c, "> 100 % : ne tient pas en SRAM")
    add("int8 en Flash : part de la Flash", f"{q_couche} / {FLASH}",
        round(100 * q_couche / FLASH, 1), "%", c, "échelles par couche")
    add("int8 copiés en RAM : part de la SRAM", f"({q_couche}+{tampons}) / {SRAM}",
        round(100 * (q_couche + tampons) / SRAM, 1), "%", c,
        "reste de la marge pour pile, code et runtime")
    return L


def mesurer_fichier(chemin):
    # Mesure : taille réelle d'un fichier de poids (octets)."""
    p = Path(chemin)
    if not p.exists():
        return None
    return ("Fichier de poids " + p.name, "taille lue sur le disque", p.stat().st_size,
            "octets", "mesuré", "float32 + en-tête de 20 octets")


def ecrire_csv(lignes, sortie):
    sortie = Path(sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    with open(sortie, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["element", "calcul", "valeur", "unite", "statut", "hypothese"])
        w.writerows(lignes)


if __name__ == "__main__":
    lignes = compter()
    m = mesurer_fichier(ROOT / "weights" / "seed42.bin")
    if m:
        lignes.append(m)
    sortie = ROOT / "artifacts" / "memoire.csv"
    ecrire_csv(lignes, sortie)
    for l in lignes:
        print(f"{l[0]:<48} {l[2]:>10} {l[3]:<10} [{l[4]}]")
    print(f"\nÉcrit : {sortie}", file=sys.stderr)