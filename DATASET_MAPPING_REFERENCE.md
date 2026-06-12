# Guide de Correspondance du Jeu de Données

## Détection de Cyberattaques sur les Systèmes Électriques (Jeu de Données UAH/ORNL)

### Origine
Créé par Tommy Morris / Jeu de données ORNL sur les systèmes électriques, classé en plusieurs catégories (15 fichiers ARFF). 
Utilisé notamment dans les travaux de Pan et al. en 2015 (IEEE TSG, IEEE TII).

## 1. La Colonne "Marker" (Marqueur)

La colonne `marker` nous permet d'identifier les différents scénarios. Son format est le suivant :

```
[numéro de scénario][localisation du défaut sur 3 chiffres][condition de charge sur 3 chiffres]
```

Dans les fichiers pré-traités que nous utilisons, ce marqueur indique tout simplement le numéro du scénario (qui va de 1 à 41). 
Il faut noter qu'il y a quelques trous dans la numérotation : les scénarios 31, 32, 33 et 34 sont complètement absents de ce jeu de données.

| Aspect | Détails |
|--------|---------|
| Type de colonne | Nombre entier (variable cible) |
| Nombre total de valeurs uniques | 37 (sur la plage allant de 1 à 41) |
| Scénarios manquants | 31, 32, 33, 34 |

## 2. Correspondance entre Scénarios et Classes

### 2.1 Classification Binaire

| Étiquette | Scénarios | Description |
|-------|-----------|-------------|
| **Normal** | 1, 2, 3, 4, 5, 6, 13, 14, 41 | Aucune attaque |
| **Attaque** | 7, 8, 9, 10, 11, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 35, 36, 37, 38, 39, 40 | Présence d'une cyberattaque |

### 2.2 Classification Multiclasse (5 Groupes pour la cible PFE)

| Classe | Scénarios | Nombre | Description |
|-------|-----------|-------|-------------|
| **No_Event** | 41 | 1 | Fonctionnement normal, aucune perturbation détectée |
| **Natural_Event** | 1, 2, 3, 4, 5, 6, 13, 14 | 8 | Défauts naturels ou simples événements de commutation |
| **Data_Injection** | 7, 8, 9, 10, 11, 12 | 6 | Attaques par injection de fausses données |
| **Remote_Tripping_Command** | 15, 16, 17, 18, 19, 20 | 6 | Attaques provoquant le déclenchement à distance des relais |
| **Relay_Setting_Change** | 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 35, 36, 37, 38, 39, 40 | 16 | Attaques qui modifient les paramètres des relais |

## 3. Les 128 Caractéristiques (Features)

### 3.1 Mesures PMU (116 colonnes au total, soit 29 variables pour 4 relais)

Chaque relais (R1, R2, R3, R4) nous fournit 29 mesures en continu :

| Préfixe | Signification | Nombre par relais |
|--------|---------|-----------------|
| `PA1:VH` à `PA3:VH` | Angle du phaseur de tension pour les phases A, B et C | 3 |
| `PM1:V` à `PM3:V` | Amplitude du phaseur de tension pour les phases A, B et C | 3 |
| `PA4:IH` à `PA6:IH` | Angle du phaseur de courant pour les phases A, B et C | 3 |
| `PM4:I` à `PM6:I` | Amplitude du phaseur de courant pour les phases A, B et C | 3 |
| `PA7:VH` à `PA9:VH` | Angle de tension pour les séquences positive, négative et nulle | 3 |
| `PM7:V` à `PM9:V` | Amplitude de tension pour les séquences positive, négative et nulle | 3 |
| `PA10:IH` à `PA12:IH` | Angle de courant pour les séquences positive, négative et nulle | 3 |
| `PM10:I` à `PM12:I` | Amplitude de courant pour les séquences positive, négative et nulle | 3 |
| `F` | Fréquence | 1 |
| `DF` | Variation de la fréquence (sa dérivée) | 1 |
| `PA:Z` | Amplitude de l'impédance apparente | 1 |
| `PA:ZH` | Angle de l'impédance apparente | 1 |
| `S` | Indicateur d'état (statut du disjoncteur) | 1 |

### 3.2 Colonnes de Journalisation (12 colonnes)

| Colonne | Signification |
|--------|---------|
| `control_panel_log1` à `control_panel_log4` | Journaux d'événements du panneau de contrôle |
| `relay1_log` à `relay4_log` | Journaux d'événements liés à la protection des relais |
| `snort_log1` à `snort_log4` | Journaux d'événements du système de détection d'intrusions (IDS) Snort |

### 3.3 Colonne Cible

| Colonne | Signification |
|--------|---------|
| `marker` | Le numéro du scénario (allant de 1 à 41) |

## 4. Fichiers de Données

* Nous avons à disposition 15 fichiers ARFF. Chacun d'eux représente un échantillon aléatoire de 1 % tiré du jeu de données principal.
* Tous ces fichiers partagent exactement la même structure (les 128 caractéristiques évoquées plus le marqueur).
* Leurs noms vont de `data1 Sampled Scenarios.csv.arff` jusqu'à `data15 Sampled Scenarios.csv.arff`.
* Pour l'entraînement et l'évaluation de nos modèles, il est fortement conseillé de les fusionner en un seul grand jeu de données.

## 5. Choix de Prétraitement

| Décision | Explication |
|----------|-----------|
| Fusion des 15 fichiers | Ils ont tous la même structure et proviennent de la même distribution statistique globale. |
| Suppression des lignes contenant `inf` dans les colonnes `PA:Z` | Cela ne représente qu'environ 0,1 % des données. Ces valeurs infinies s'expliquent par une division par zéro lors du calcul de l'impédance. |
| Séparation stratifiée 80/20 | Cette méthode est cruciale car elle permet de conserver les mêmes proportions de classes entre l'entraînement et le test. |
| Utilisation de StandardScaler | La normalisation par le score Z est indispensable pour assurer la performance des modèles basés sur les distances. |
| Application de SMOTE (sur l'entraînement uniquement) | Cette technique corrige le déséquilibre des classes. On l'applique seulement sur les données d'entraînement pour éviter toute fuite d'information vers l'ensemble de test. |
| Encodage des étiquettes (LabelEncode) | Une étape technique requise par les classificateurs de la bibliothèque sklearn, à la fois pour le binaire et le multiclasse. |
