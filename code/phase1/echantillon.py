

import glob
from stats import read_trec

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"

FR = {"le", "la", "les", "des", "et", "est", "pour", "dans", "que", "une"}
EN = {"the", "and", "of", "to", "in", "is", "for", "with", "that", "this"}

fichiers = sorted(glob.glob(CORPUS_GLOB))
compte = {"français": 0, "anglais": 0, "autre/indécis": 0}

for f in fichiers:
    for i, (docno, texte) in enumerate(read_trec(f, max_docs=30)):
        if i == 0 and f == fichiers[0]:
            print("Exemple de docno :", docno)
        mots = texte.lower().split()
        nb_fr = sum(m in FR for m in mots)
        nb_en = sum(m in EN for m in mots)
        if nb_fr > nb_en:
            compte["français"] += 1
        elif nb_en > nb_fr:
            compte["anglais"] += 1
        else:
            compte["autre/indécis"] += 1

print("Fichiers lus :", len(fichiers))
print(compte)