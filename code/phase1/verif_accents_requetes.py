import os
import pickle
import unicodedata
from collections import defaultdict
from preprocessing import preprocess_text

BASE = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French"
PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "collect.pkl")


def sans_accents(mot):
    return "".join(c for c in unicodedata.normalize("NFD", mot)
                   if unicodedata.category(c) != "Mn")


requetes = {}
with open(BASE + r"\Queries\train.tsv", encoding="utf-8-sig") as f:
    for ligne in f:
        if ligne.strip():
            qid, _, texte = ligne.rstrip("\n").partition("\t")
            requetes[qid.strip()] = texte.strip()

with open(PKL, "rb") as f:
    tf = pickle.load(f)["tf"]

mots_req = {m for q in requetes.values() for m in preprocess_text(q, stem=False)}
cles = {sans_accents(m) for m in mots_req}

variantes = defaultdict(list)
for mot, n in tf.items():
    cle = sans_accents(mot)
    if cle in cles:
        variantes[cle].append((mot, n))

problemes = []
for m in sorted(mots_req):
    ecritures = sorted(variantes.get(sans_accents(m), []), key=lambda x: -x[1])
    exact = tf.get(m, 0)
    if ecritures and ecritures[0][0] != m and ecritures[0][1] > 10 * max(exact, 1):
        problemes.append((m, exact, ecritures[0]))

print("Mots de requête distincts :", len(mots_req))
print("Mots dont l'écriture accentuée domine largement dans le corpus :", len(problemes))
for m, exact, (v, n) in problemes[:30]:
    print(f"  {m:14} dans le corpus : {exact:8}   forme dominante : {v} ({n})")

print("\nRequêtes avec un chiffre :")
for qid, q in requetes.items():
    if any(c.isdigit() for c in q):
        print("  ", q)