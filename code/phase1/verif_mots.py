import glob
from stats import read_trec

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"

fichiers = sorted(glob.glob(CORPUS_GLOB))
trouves = 0

for docno, texte in read_trec(fichiers[0]):
    mots = texte.lower().split()
    if "tention" in mots:
        i = mots.index("tention")
        print(docno, "...", " ".join(mots[max(0, i - 8): i + 8]), "...")
        trouves += 1
        if trouves == 5:
            break