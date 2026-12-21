# Hypothèse — avant de mesurer

Groupe : TEMMA

Commit avant résultats : b3954e4

Nous pensons que :
- à 8 bits, la reconnaissance ne baisse pas d'au moins 1 point (ni propre ni bruitée), quelle que soit la graine et l'échelle ;
- le premier niveau qui franchit le seuil est 4 bits, d'abord avec l'échelle globale et sur les images bruitées ;
- à 2 bits (trois niveaux : −s, 0, +s), le seuil est franchi dans tous les cas.

Parce que :
- à 8 bits il y a 255 niveaux : l'erreur d'arrondi est au plus s/2, soit environ 0,4 % du plus grand poids ;
- W2 a probablement des poids plus grands que W1 : avec une échelle globale, c'est lui qui fixe s, donc W1 est codée avec peu de niveaux, alors qu'une échelle par couche règle chaque matrice séparément ;
- à 2 bits, presque tous les petits poids sont arrondis à zéro.

L’hypothèse sera contredite si :
- 8 bits perd au moins 1 point dans au moins un cas ;
- ou 4 bits ne franchit le seuil dans aucun cas, ou 2 bits ne le franchit pas ;
- ou l'échelle par couche est moins bonne que l'échelle globale dans la majorité des cas.

Protocole commun : bits 32/8/4/2, trois graines, échelles globales et par couche, même bruit MNIST. Seuil : baisse d’au moins un point face au FP32 de la même graine et condition.

Après mesures : CSV, observations, limite et prochaine expérience indépendante.
