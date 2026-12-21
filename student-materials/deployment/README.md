# Déploiement et inférence

Le programme inference.c réalise la propagation avant
du réseau 784 -> 100 -> 10.

Il utilise les poids au format INEMMLP1.

## Compilation

gcc -O2 -std=c11 -Wall -Wextra \
inference.c -o inference -lm

## Vérification

Le programme accepte l'option --check pour afficher
les dix sorties du réseau sur la première image.

## Benchmark

Le programme src/benchmark.py compile automatiquement
le programme C et réalise les mesures.

Les mesures sont réalisées sur PC.

La quantification reconstruit les poids en float32.
Elle ne constitue pas une inférence entière accélérée.
