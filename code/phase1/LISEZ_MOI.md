# Phase 1 : squelette (échéance 3 décembre)

Installation :
    pip install -r requirements.txt
    python -c "import nltk; nltk.download('stopwords')"

Fichiers :
- preprocessing.py : nettoyage du français 
- stats.py : lecture du corpus TREC + statistiques 
- 01_exploration.ipynb : statistiques + les 7 graphiques demandés
- sample_data/mini.trec : mini corpus de 6 documents pour tester

Ouvrir le notebook : jupyter notebook 01_exploration.ipynb
Il tourne tel quel sur le mini corpus. Remplacer CORPUS_GLOB par le vrai dossier ensuite.
