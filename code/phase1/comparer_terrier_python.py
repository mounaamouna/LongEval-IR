import glob
from collections import Counter
import pyterrier as pt
from stats import read_trec
from preprocessing import preprocess_text

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"
fichiers = sorted(glob.glob(CORPUS_GLOB))

# Côté Terrier
index = pt.IndexFactory.of(r"D:\projet_ri\index_test")
st = index.getCollectionStatistics()
print("TERRIER : tokens =", st.getNumberOfTokens(), "| termes =", st.getNumberOfUniqueTerms())

terrier = {}
for kv in index.getLexicon():
    terrier[kv.getKey()] = kv.getValue().getFrequency()

# Côté Python (avec stemming, comme pour l'index)
python = Counter()
for docno, texte in read_trec(fichiers, max_docs=200):
    python.update(preprocess_text(texte))
print("PYTHON  : tokens =", sum(python.values()), "| termes =", len(python))

# Termes présents d'un seul côté
seulement_python = {t: n for t, n in python.items() if t not in terrier}
seulement_terrier = {t: n for t, n in terrier.items() if t not in python}
print("\nTermes uniquement en Python :", len(seulement_python))
print(sorted(seulement_python.items(), key=lambda x: -x[1])[:15])
print("Termes uniquement dans Terrier :", len(seulement_terrier))
print(sorted(seulement_terrier.items(), key=lambda x: -x[1])[:15])

# Quelques mots vides doivent être absents de l'index
for mot in ["the", "and", "le", "de", "qu"]:
    print(f"'{mot}' dans l'index Terrier :", mot in terrier)