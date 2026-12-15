import glob
import re
from stats import read_trec

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"

MOTIF = re.compile(r"\w- \w")

fichiers = sorted(glob.glob(CORPUS_GLOB))
nb_docs = 0
nb_docs_avec = 0
total_motifs = 0
exemples = []

for f in fichiers:
    for docno, texte in read_trec(f, max_docs=30):
        nb_docs += 1
        trouves = MOTIF.findall(texte)
        if trouves:
            nb_docs_avec += 1
            total_motifs += len(trouves)
            if len(exemples) < 15:
                m = MOTIF.search(texte)
                exemples.append(texte[max(0, m.start() - 15): m.end() + 15].replace("\n", " "))

print("Documents lus :", nb_docs)
print("Documents contenant le motif :", nb_docs_avec)
print("Total de motifs :", total_motifs)
print("\nExemples :")
for e in exemples:
    print(" ...", e, "...")