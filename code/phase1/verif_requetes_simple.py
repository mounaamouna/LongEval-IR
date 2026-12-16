import unicodedata
from validate import load_qrels_df
from preprocessing import preprocess_text

BASE = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French"

requetes = {}
with open(BASE + r"\Queries\train.tsv", encoding="utf-8-sig") as f:
    for ligne in f:
        if ligne.strip():
            qid, _, texte = ligne.rstrip("\n").partition("\t")
            requetes[qid.strip()] = texte.strip()

qrels_ids = set(load_qrels_df(BASE + r"\Qrels\train.txt")["qid"])


def a_un_accent(t):
    return any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", t))


print("Requêtes lues :", len(requetes))
print("Requêtes présentes dans les qrels :", len(set(requetes) & qrels_ids))
print("Requêtes avec au moins un accent :", sum(a_un_accent(q) for q in requetes.values()))
print("Requêtes avec un chiffre :", sum(any(c.isdigit() for c in q) for q in requetes.values()))

print("\nExemples (avant -> après prétraitement) :")
for qid, q in list(requetes.items())[:10]:
    print(f"  {q!r:45} -> {preprocess_text(q)}")