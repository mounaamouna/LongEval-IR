import glob
import os
import pickle
import re
from stats import read_trec

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "collect.pkl")

with open(PKL, "rb") as f:
    d = pickle.load(f)

vides = {docno for docno, n in zip(d["docnos"], d["lengths"]) if n == 0}
print("Documents de longueur 0 après prétraitement :", len(vides))

fichiers = sorted(glob.glob(CORPUS_GLOB))

# 1. Combien sont vides dans le texte lu par read_trec ?
trouves = 0
vraiment_vides = 0
for docno, texte in read_trec(fichiers):
    if docno in vides:
        trouves += 1
        if not texte.strip():
            vraiment_vides += 1
        if trouves == len(vides):
            break
print("Texte vide dès la lecture :", vraiment_vides)
print("Texte non vide mais réduit à 0 par le prétraitement :", trouves - vraiment_vides)

# 2. Blocs bruts de 5 documents vides
print("\nBLOCS BRUTS :")
affiches = 0
for chemin in fichiers:
    bloc = []
    with open(chemin, encoding="utf-8", errors="ignore") as f:
        for ligne in f:
            if "<DOC>" in ligne:
                bloc = []
            bloc.append(ligne.rstrip("\n"))
            if "</DOC>" in ligne:
                m = re.search(r"<DOCNO>(.*?)</DOCNO>", " ".join(bloc))
                if m and m.group(1).strip() in vides:
                    print(m.group(1))
                    for l in bloc[:8]:
                        print("    ", repr(l[:120]))
                    affiches += 1
                    if affiches == 5:
                        raise SystemExit