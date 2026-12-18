# Quick, Draw! — Étude comparative de modèles génératifs

**Anne-Laure Valony et Jennifer Zahora — ECE Paris**  
Projet GenAI — Décembre 2026

## 1. Présentation du projet

Ce projet étudie et compare quatre modèles génératifs conditionnels
pour la génération de croquis à partir d'une catégorie donnée.

L'objectif est d'évaluer la reconnaissance, la diversité, le réalisme
et le coût de calcul des images générées.

Le critère de réussite fixé initialement est un taux de reconnaissance
d'au moins 60 % sur 1 000 croquis générés pour au moins un des quatre niveaux.

## 2. Jeu de données

- Source : [Google Quick, Draw! NumPy Bitmap](https://github.com/googlecreativelab/quickdraw-dataset#numpy-bitmaps-npy)
- Licence : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Taille : 20 000 images en niveaux de gris de 28 × 28 pixels
- Nombre de catégories : 10
- Répartition : 2 000 images par catégorie

| Ensemble | Nombre d'images |
|---|---:|
| Entraînement | 16 000 |
| Validation | 2 000 |
| Test | 2 000 |

Les catégories retenues sont : pomme, soleil, maison, arbre,
parapluie, chat, poisson, voiture, vélo et papillon.

## 3. Modèles génératifs

| Niveau | Modèle | Description |
|---|---|---|
| 0 | CVAE | Autoencodeur variationnel conditionnel |
| 1 | CGAN | Réseau antagoniste génératif conditionnel |
| 2 | DDPM | Diffusion en espace pixel avec Classifier-Free Guidance |
| 3 | Diffusion latente | Diffusion dans l'espace latent du VAE du niveau 0 |

Le niveau 2 comprend une comparaison des échantillonneurs DDPM
et DDIM avec 10, 20 et 50 étapes de génération.

Le niveau 3 réutilise le VAE du niveau 0 afin d'étudier le compromis
entre qualité de génération et coût de calcul.

## 4. Protocole expérimental

Les quatre niveaux utilisent les mêmes données d'entraînement,
les mêmes catégories et une liste commune de graines aléatoires.

Le fichier `protocol.json` contient les paramètres expérimentaux.
Le fichier `cases.csv` contient les 1 000 couples catégorie/graine
utilisés pour la génération.

Un classifieur CNN est entraîné une seule fois sur les images réelles.
Il atteint une exactitude de 92,55 % sur le jeu de test réel.

Les métriques utilisées sont :

- Taux de reconnaissance des catégories.
- Couverture des catégories.
- Diversité intra-classe, relativement aux images réelles.
- KID adapté aux représentations du CNN.
- Temps d'entraînement et de génération de 100 images.
- Test humain à l'aveugle auprès de 10 participants.
- Comparaison des résultats cas par cas.

Le KID est calculé sur les représentations du CNN commun et non
sur celles d'Inception. Ses valeurs ne sont donc pas directement
comparables aux valeurs du KID Inception standard.

La perte du VAE est implémentée explicitement dans `project.py`,
sans bibliothèque spécialisée dans les VAE.

## 5. Résultats

| Métrique | CVAE | CGAN | DDPM | Diffusion latente |
|---|---:|---:|---:|---:|
| Reconnaissance CNN (%) | 62,7 | 10,3 | 12,2 | 31,5 |
| Couverture (%) | 100 | 20 | 90 | 90 |
| Ratio de diversité | 0,655 | 0,519 | 1,032 | 1,307 |
| KID adapté | 1578,18 | 1399,30 | 1531,15 | 1034,95 |
| Temps d'entraînement (s) | 72,02 | 129,53 | 1800,23 | 31,68 |
| Génération de 100 images (s) | 0,0024 | 0,0019 | 4,6724 | 0,0206 |
| Images jugées humaines (%) | 47,5 | 12,5 | 22,5 | 65,0 |

Les résultats des niveaux 2 et 3 correspondent à la variante
principale DDIM à 20 étapes.

Le coût cumulé de la diffusion latente, incluant l'entraînement
du VAE, est de 103,70 secondes.

Le léger dépassement de 0,23 seconde de la limite d'entraînement
du DDPM provient du contrôle du temps entre les mini-lots.

L'objectif initial de 60 % est atteint par le VAE.

La diffusion latente obtient le meilleur résultat au test humain
et réduit fortement le coût de calcul par rapport à la diffusion
en espace pixel. Elle reste cependant moins performante que le VAE
en reconnaissance des catégories.

Le test humain repose sur 20 images, dont 4 par modèle et 4 images
réelles, évaluées par 10 participants, soit 200 jugements.
La taille réduite de cet échantillon limite la généralisation
des résultats.

## 6. Structure du dépôt

| Fichier | Description |
|---|---|
| `QuickDraw_GenAI.ipynb` | Notebook principal et résultats expérimentaux |
| `project.py` | Architectures, préparation des données et entraînement |
| `eval.py` | Calcul des métriques et évaluation humaine |
| `protocol.json` | Paramètres expérimentaux |
| `cases.csv` | Classes et graines de génération |
| `results.csv` | Résultats quantitatifs par variante |
| `human_results.csv` | Résultats du test humain |
| `requirements.txt` | Dépendances Python |
| `README.md` | Documentation du projet |

## 7. Reproductibilité

### Installation

Cloner le dépôt puis installer les dépendances :

```bash
git clone https://github.com/annlaur/Projet-GenAI.git
cd Projet-GenAI
pip install -r requirements.txt
```

### Recalcul des résultats sans réentraînement

Les données préparées, les modèles entraînés, les générations
et les réponses anonymisées du test humain sont disponibles
dans l'archive suivante :

[Archive de reproduction — reproduction.zip (29,88 Mo)](https://drive.google.com/file/d/1FUDpEpbPdd8Mbfh4diReggcviWZB8V-j/view?usp=sharing)

Télécharger et décompresser cette archive à la racine du dépôt,
en conservant l'arborescence des dossiers `data/`, `models/`
et `outputs/`.

Exécuter ensuite :

```bash
python eval.py --human
```

Cette commande recalcule les métriques quantitatives,
les comparaisons par cas et les résultats du test humain.

### Reproduction complète dans Google Colab

Le notebook est compatible avec Google Colab et configuré
par défaut pour une exécution sur CPU.

1. Placer les fichiers du dépôt dans Google Drive, dans
   `MyDrive/quickdraw-genai`.
2. Ouvrir le notebook `QuickDraw_GenAI.ipynb` dans Colab.
3. Exécuter les cellules dans l'ordre.

Le téléchargement et la préparation des données sont automatisés.
Les checkpoints existants permettent d'éviter le réentraînement.

Pour reproduire les entraînements intégralement, utiliser une
copie distincte du projet sans les checkpoints ni les générations
archivées et adapter le chemin ROOT dans le notebook.

## 8. Utilisation d'assistance IA

ChatGPT a été utilisé pour la structuration du projet,
l'implémentation initiale des modèles, la préparation du protocole,
l'assistance technique et l'aide à l'interprétation des résultats.

Les résultats présentés proviennent des exécutions expérimentales
du notebook et des réponses recueillies lors du test humain.
