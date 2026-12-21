# Protocole de mesure de l'inférence

## Objectif

Comparer le temps d'inférence du réseau 784 -> 100 -> 10
selon la précision de ses poids.

## Versions comparées

- FP32 : référence.
- 8 bits : global et par couche.
- 4 bits : global et par couche.
- 2 bits : global et par couche.

## Modèles

Graines utilisées :
- 42
- 43
- 44

Les mêmes poids initiaux sont utilisés pour les comparaisons
entre les différentes précisions.

## Protocole

- Programme C commun.
- Compilation GCC avec -O2.
- Horloge CLOCK_MONOTONIC.
- 100 appels d'échauffement.
- K commence à 1.
- K est doublé jusqu'à atteindre 100 ms.
- Maximum : 2^24 appels.
- Trois campagnes.
- Dix paires par campagne.
- Inversion de l'ordre référence/variante.
- Même K pour les deux membres d'une paire.

## Entrées

Les images MNIST sont préparées avant le chronométrage.
Elles sont parcourues de manière déterministe et cyclique.

## Mesures

Pour chaque lot :
- Durée totale en nanosecondes.
- Nombre d'appels K.
- Durée par inférence.
- Checksum.

Formule :

temps par inférence = durée totale / K

## Statistiques

Calcul de :
- Médiane.
- Minimum.
- Maximum.

## Limites

Les mesures sont effectuées sur un PC.

Les poids quantifiés sont reconstruits en float32.
Il ne s'agit pas d'une véritable inférence entière.

Aucune mesure sur Raspberry Pi ou RP2040.
Aucune mesure énergétique.