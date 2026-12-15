import glob
import unicodedata
from collections import Counter, defaultdict
from stats import read_trec
from preprocessing import preprocess_text

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"


def sans_accents(mot):
    return "".join(
        c for c in unicodedata.normalize("NFD", mot)
        if unicodedata.category(c) != "Mn"
    )


compteur = Counter()
for f in sorted(glob.glob(CORPUS_GLOB)):
    for docno, texte in read_trec(f, max_docs=30):
        compteur.update(preprocess_text(texte, stem=False))

groupes = defaultdict(list)
for mot, n in compteur.items():
    groupes[sans_accents(mot)].append((mot, n))
doubles = {k: v for k, v in groupes.items() if len(v) >= 2}

print("Mots différents :", len(compteur))
print("Groupes avec plusieurs écritures (accent / sans accent) :", len(doubles))

tri = sorted(doubles.values(), key=lambda v: -sum(n for _, n in v))
print("\nLes 20 plus fréquents :")
for v in tri[:20]:
    print(sorted(v, key=lambda x: -x[1]))