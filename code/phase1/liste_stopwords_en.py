import glob
from collections import Counter
from spacy.lang.en.stop_words import STOP_WORDS as EN_STOP
from stats import read_trec
from preprocessing import preprocess_text, _STOPWORDS as FR_STOP

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"

FR = {"le", "la", "les", "des", "et", "est", "pour", "dans", "que", "une"}
EN = {"the", "and", "of", "to", "in", "is", "for", "with", "that", "this"}

candidats = {w for w in EN_STOP if w not in FR_STOP}
cpt_fr, cpt_en = Counter(), Counter()

for f in sorted(glob.glob(CORPUS_GLOB)):
    for docno, texte in read_trec(f, max_docs=30):
        mots = texte.lower().split()
        nb_fr = sum(m in FR for m in mots)
        nb_en = sum(m in EN for m in mots)
        if nb_fr == nb_en:
            continue
        cible = cpt_fr if nb_fr > nb_en else cpt_en
        cible.update(m for m in preprocess_text(texte, stem=False) if m in candidats)

surs, a_verifier = [], []
for m in sorted(candidats):
    fr, en = cpt_fr[m], cpt_en[m]
    if fr + en < 100:
        continue
    (surs if en >= 10 * max(fr, 1) else a_verifier).append((m, fr, en))

print("Candidats testés :", len(candidats))
print("\nSÛRS (EN >= 10 x FR) :")
print(sorted(m for m, _, _ in surs))
print("\nÀ VÉRIFIER À LA MAIN :")
for m, fr, en in a_verifier:
    print(f"  {m:12} FR={fr:6}  EN={en:6}")

import os

EXCLUS = {"are", "if", "put", "do", "must", "one", "will",
          "full", "off", "out", "up", "last", "made"}

finale = sorted(m for m, _, _ in surs if m not in EXCLUS)

chemin = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stopwords_en_ajoutes.txt")
if not os.path.exists(chemin):
    with open(chemin, "w", encoding="utf-8") as f:
        f.write("\n".join(finale))
    print(len(finale), "mots écrits dans", chemin)
else:
    print("Le fichier existe déjà, il n'est pas écrasé.")