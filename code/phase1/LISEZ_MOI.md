# Phase 1 – Prétraitement et exploration du corpus

## 1. Présentation

Cette première phase du projet consiste à préparer et explorer le corpus français LongEval dans le cadre d'un projet de recherche d'information (RI).

Elle comprend :
- Le prétraitement linguistique des documents.
- La lecture et l'analyse du format TREC.
- L'extraction de statistiques descriptives du corpus.
- La génération de graphiques pour étudier les caractéristiques lexicales.
- La validation du prétraitement.

## 2. Installation

Installer les dépendances nécessaires :

```bash
pip install -r requirements.txt
```

Télécharger les stopwords français de NLTK :

```bash
python -c "import nltk; nltk.download('stopwords')"
```

## 3. Organisation des fichiers

```text
phase1/
│
├── preprocessing.py
├── stats.py
├── exploration.py
├── validate.py
├── requirements.txt
│
└── sample_data/
    └── mini.trec
```

## 4. Description des fichiers


| `preprocessing.py` | Nettoyage et normalisation des textes français : tokenisation, minuscules, suppression de la ponctuation, stopwords et stemming. |
| `stats.py` | Lecture des documents au format TREC et calcul des statistiques descriptives. |
| `exploration.py` | Exploration du corpus, calcul des statistiques lexicales et génération des 7 graphiques demandés. |
| `validate.py` | Vérification de la qualité et de la cohérence du prétraitement. |
| `sample_data/mini.trec` | Mini-corpus de 6 documents utilisé pour tester le fonctionnement des scripts. |

 ## 5. Exécution

Les scripts doivent être exécutés depuis le dossier `phase1`.

## Exploration du corpus

```bash
python exploration.py
```

Ce script permet de calculer les statistiques du corpus et de générer les graphiques d'exploration.

### Validation du prétraitement

```bash
python validate.py
```

Ce script permet de vérifier le résultat du prétraitement et de détecter d'éventuels problèmes, notamment les documents devenus vides.

## 6. Résultats

Les graphiques générés sont enregistrés dans le dossier `figures/`.

Ils permettent notamment d'étudier :
- La distribution des longueurs des documents.
- La fréquence des termes.
- La loi de Zipf.
- La richesse du vocabulaire.
- Les caractéristiques lexicales du corpus.

## 7. Objectif de la phase

L'objectif final est d'obtenir un corpus propre, normalisé et exploitable pour les étapes suivantes du système de recherche d'information, notamment l'indexation et l'évaluation des modèles de recherche.