# Puissance mécanique en montée à vélo

## Périmètre

Le module Montées calcule la puissance uniquement à vélo. Il ignore les watts des appareils, les estimations de plateformes et l’ancien champ de cache `wKgEst`. Les activités identifiées comme virtuelles, électriques ou en intérieur sont écartées. Un sport déjà réduit à RIDE par l’import peut masquer ces distinctions. Les descentes et les autres sports gardent leurs indicateurs de dénivelé et de vitesse.

## Modèle

Bilan simplifié inspiré de [Martin et al., 1998](https://doi.org/10.1123/jab.14.3.276). La puissance nette moyenne estimée au pédalier vaut la somme des travaux suivants divisée par le rendement de transmission puis par la durée écoulée.

| Terme | Travail en joules |
|---|---|
| Gravité | masse totale × 9,80665 × variation nette d’altitude |
| Roulement | masse totale × 9,80665 × Crr × distance horizontale |
| Air | somme de 0,5 × densité × CdA × vitesse relative × valeur absolue de la vitesse relative × déplacement |
| Énergie cinétique | 0,5 × masse totale × différence des vitesses au carré |

La masse totale inclut cycliste, vélo et équipement. Le dénominateur des W/kg est la masse du cycliste seul. La vitesse relative additionne la vitesse au sol et le vent de face. La densité vaut 1,225 × exp(−altitude / 8 500) en kg/m³. La vitesse horizontale lissée sur huit secondes approxime la vitesse sur route pour la traînée et l’inertie. La distance GPS est prioritaire, avec repli sur la vitesse enregistrée en absence de GPS exploitable.

Les valeurs initiales décrivent un scénario routier ajustable, avec 10 kg de matériel, Crr de 0,005, CdA de 0,32 m², rendement de 97 % et vent nul. Si la masse est absente, 70 kg sert d’exemple. Une configuration s’applique à tout l’historique filtré. Ni le freinage, ni l’aspiration, ni l’inertie de rotation des roues, ni les changements de direction du vent ne sont identifiés. Le modèle additionne le travail net, ce qui peut sous-estimer le pédalage en présence de freinages. Aucun ajustement aux mesures de puissance de la montre.

## Records et qualité des données

La recherche balaie les fenêtres de 1 à 180 minutes à gain net positif dans les montées filtrées. Les pauses enregistrées comptent. On interpole le travail cumulé aux extrémités, en testant les débuts et les fins coïncidant avec les échantillons. Les durées sans fenêtre admissible restent absentes. Une moyenne complète requiert un seul bloc avec les deux bornes à 25 m près.

Avant lissage, séparer les blocs aux temps non croissants, aux trous de plus de 30 secondes et aux sauts d’altitude dépassant 4 m plus 45 % du déplacement horizontal observé sur les cinq dernières secondes. Cette règle empirique évite notamment qu’un saut vertical à l’arrêt crée un faux record. Les portions continues restent utilisables. Les seuils ne garantissent pas la qualité du GPS.

## Incertitude

La simulation optionnelle recalcule chaque maximum sur les fenêtres admissibles avec 1 024 tirages, graine 20270101. La méthode suit le principe de propagation des distributions du [JCGM 101](https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf). Hypothèses exploratoires par défaut, sans étalonnage individuel.

- Masse cycliste et CdA communs à l’historique, lois lognormales avec écarts-types de 0,5 kg et 10 %.
- Par sortie, vent longitudinal et dérive altimétrique normaux, écarts-types de 1 m/s et 3 m/h. Roulement et échelle de distance lognormaux, écarts-types relatifs de 20 % et 1 %.
- Par bloc, erreur altimétrique gaussienne corrélée sur 60 s, écart-type de 2 m. Le bruit affecte le travail gravitaire. La densité, les bornes, le rendement et le poids du matériel restent fixés.

La bande relie les quantiles 2,5 % et 97,5 % des maxima perturbés. Le choix du maximum peut décaler les deux quantiles vers le haut. La stabilité indique la fréquence de victoire du même segment. Ces valeurs ne garantissent aucune précision sur le terrain. Une validation absolue demanderait un essai indépendant sur parcours instrumenté.

## Vérification

Sur une base mono-athlète hors ligne et son Parquet correspondant, l’audit resegmente les traces disponibles sans les exclusions manuelles. Aucun fichier brut de puissance n’est ouvert.

```bash
.venv/bin/python -m pytest -q
AUDIT_DB=/chemin/vers/copie.duckdb RIDER_KG=70 .venv/bin/python -m scripts.audit_climb_power
```
