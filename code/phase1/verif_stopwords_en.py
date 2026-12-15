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

print("Mots candidats :", len(candidats))
print("\nCandidats les plus fréquents dans les documents devinés FRANÇAIS :")
for m, n in cpt_fr.most_common(25):
    print(f"  {m:12} FR={n:6}  EN={cpt_en[m]:6}")