
import os
import glob
import math
from collections import Counter
from functools import partial

import matplotlib
matplotlib.use("Agg")


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import scipy.sparse as sp

from sklearn.feature_extraction.text import TfidfVectorizer
from wordcloud import WordCloud

from preprocessing import preprocess_text
from stats import read_trec, collect, summary, zipf_exponent
from validate import validate_collection, check_docno_qrels_consistency

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"

QRELS_PATH = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Qrels\train.txt"

MAX_DOCS = None
MIN_DF = 5
N_HEATMAP = 12
N_TERMES_HEATMAP = 18
N_TFIDF = 1000

DOSSIER = os.path.dirname(os.path.abspath(__file__))
FIGURES = os.path.join(DOSSIER, "figures")
os.makedirs(FIGURES, exist_ok=True)


def sauver(nom):
    chemin = os.path.join(FIGURES, nom)
    plt.tight_layout()
    plt.savefig(chemin, dpi=150)
    plt.close()
    print("Figure enregistrée :", chemin)

print("\nVALIDATION DU CORPUS ")

val = validate_collection(
    CORPUS_GLOB,
    qrels_path=QRELS_PATH,
    sample_read_trec=read_trec
)

print("Validation collection :", val)

if not val["valid"]:
    raise SystemExit(
        "Collection invalide : " + " | ".join(val["errors"])
    )

fichiers = sorted(glob.glob(CORPUS_GLOB))

print("Nombre de fichiers trouvés :", len(fichiers))

if not fichiers:
    raise SystemExit("Aucun fichier trouvé. Vérifie CORPUS_GLOB.")

print("\n TRAITEMENT DES DOCUMENTS")
prep = partial(preprocess_text, stem=False)

d = collect(
    read_trec(fichiers, max_docs=MAX_DOCS),
    prep
)
import pickle
with open(os.path.join(FIGURES, "collect.pkl"), "wb") as f:
    pickle.dump(d, f)
print("Résultats sauvegardés dans collect.pkl")



print("Nombre total de documents traités :", len(d["docnos"]))

if QRELS_PATH:
    cons = check_docno_qrels_consistency(
        d["docnos"],
        QRELS_PATH
    )
    print("Cohérence docno / qrels :", cons)

s = summary(d)

tableau = pd.DataFrame(
    [
        (k, v)
        for k, v in s.items()
        if k not in ("Top 20 mots", "Top termes IDF")
    ],
    columns=["Statistique", "Valeur"]
)

L = np.array(d["lengths"])
N = len(L)

if N == 0:
    raise SystemExit("Aucun document n'a été traité.")

nb_vides = int((L == 0).sum())

print("\nNombre de documents :", N)
print("Nombre total de tokens :", sum(d["lengths"]))
print("Taille du vocabulaire :", len(d["tf"]))


freqs_tri = np.array(
    sorted(d["tf"].values(), reverse=True)
)

rangs = np.arange(1, len(freqs_tri) + 1)

r_min = 10
r_max = min(10000, len(freqs_tri))

if r_max >= r_min:
    x = np.log10(rangs[r_min - 1:r_max])
    y = np.log10(freqs_tri[r_min - 1:r_max])

    pente, intercept = np.polyfit(x, y, 1)

    alpha_10_10000 = -pente
    r2_10_10000 = np.corrcoef(x, y)[0, 1] ** 2
else:
    alpha_10_10000 = float("nan")
    r2_10_10000 = float("nan")


idf_corpus = {
    t: math.log10(N / df)
    for t, df in d["df"].items()
    if df >= MIN_DF
}

top_idf_filtre = sorted(
    idf_corpus,
    key=idf_corpus.get,
    reverse=True
)[:20]


if not d["vocab_growth"]:
    raise SystemExit("Impossible de calculer la loi de Heaps : aucun token.")

T_pts, V_pts = zip(*d["vocab_growth"])

x_heaps = np.log10(T_pts)
y_heaps = np.log10(V_pts)

beta, log_K = np.polyfit(x_heaps, y_heaps, 1)

K = 10 ** log_K

print("\n LOI DE HEAPS ")
print(f"K = {K:.4f}")
print(f"Beta = {beta:.4f}")

supplement = pd.DataFrame(
    [
        ("Nombre de fichiers", len(fichiers)),
        ("Nombre de documents traités", N),
        ("Documents de longueur 0", nb_vides),
        ("Exposant de Zipf (rangs 10-10000)", round(alpha_10_10000, 3)),
        ("R² (Zipf, rangs 10-10000)", round(r2_10_10000, 3)),
        ("Paramètre K de Heaps", round(K, 4)),
        ("Paramètre beta de Heaps", round(beta, 4)),
        (f"Termes avec df >= {MIN_DF}", len(idf_corpus))
    ],
    columns=["Statistique", "Valeur"]
)

tableau = pd.concat(
    [tableau, supplement],
    ignore_index=True
)

tableau["Valeur"] = tableau["Valeur"].apply(
    lambda v: (
        f"{v:,.0f}".replace(",", " ")
        if isinstance(v, (int, float, np.integer, np.floating))
        and float(v).is_integer()
        else f"{v:g}"
        if isinstance(v, (int, float, np.integer, np.floating))
        else str(v)
    )
)

print("\nTABLEAU DES STATISTIQUES ")
print(tableau.to_string(index=False))

tableau.to_csv(
    os.path.join(FIGURES, "statistiques.csv"),
    index=False
)

print("\n20 mots les plus fréquents :")
print(s["Top 20 mots"])

print("\nTermes à IDF élevé (sans filtre) :")
print(s["Top termes IDF"])

print(f"\nTermes à IDF élevé (df >= {MIN_DF}) :")
print(top_idf_filtre)

print("\nGENERATION DES GRAPHIQUES ")
top_mots = s["Top 20 mots"]

if top_mots:
    mots, freqs = zip(*top_mots)

    plt.figure(figsize=(7, 5))
    plt.barh(mots[::-1], freqs[::-1])
    plt.title("20 mots les plus fréquents (hors stopwords)")
    plt.xlabel("Fréquence")
    sauver("1_top20_mots.png")

plt.figure(figsize=(7, 5))
plt.barh(mots[::-1], freqs[::-1])
plt.title("20 mots les plus fréquents (hors stopwords)")
plt.xlabel("Fréquence")
sauver("1_top20_mots.png")

plt.figure(figsize=(7, 4))

plt.hist(L, bins=50)

plt.axvline(
    L.mean(),
    color="red",
    label=f"moyenne = {L.mean():.0f}"
)

plt.axvline(
    np.median(L),
    color="green",
    linestyle="--",
    label=f"médiane = {np.median(L):.0f}"
)

plt.xlabel("Longueur (mots)")
plt.ylabel("Nombre de documents")
plt.legend()

sauver("2_longueur_documents.png")


dfs = np.array(list(d["df"].values()))

if len(dfs) == 0:
    raise SystemExit("Aucun terme après le prétraitement.")

plt.figure(figsize=(7, 4))

plt.hist(
    dfs,
    bins=np.logspace(0, np.log10(dfs.max() + 1), 40)
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("df(t) : nombre de documents contenant le mot")
plt.ylabel("Nombre de mots")

sauver("3_distribution_df.png")

wc = WordCloud(
    width=800,
    height=400,
    background_color="white"
).generate_from_frequencies(
    dict(d["tf"].most_common(200))
)

plt.figure(figsize=(9, 4.5))
plt.imshow(wc)
plt.axis("off")

sauver("4_nuage_de_mots.png")

alpha, r2 = zipf_exponent(d["tf"])

plt.figure(figsize=(6, 4))

plt.loglog(
    rangs,
    freqs_tri,
    ".",
    markersize=2,
    label="données"
)

if r_max >= r_min:
    ajuste = (
        10 ** intercept
        * rangs[r_min - 1:r_max] ** pente
    )

    plt.loglog(
        rangs[r_min - 1:r_max],
        ajuste,
        "r-",
        label=f"ajustement (α={alpha_10_10000:.2f})"
    )

plt.xlabel("Rang")
plt.ylabel("Fréquence")

plt.title(
    f"Zipf : α complet = {alpha:.2f} (R² = {r2:.2f})"
)

plt.legend()

sauver("5_zipf.png")



plt.figure(figsize=(6, 4))

plt.loglog(
    T_pts,
    V_pts,
    "-o",
    markersize=3,
    label="Données"
)

heaps_ajuste = K * np.array(T_pts) ** beta

plt.loglog(
    T_pts,
    heaps_ajuste,
    "r--",
    label=f"Ajustement (β={beta:.3f})"
)

plt.xlabel("Nombre de mots lus")
plt.ylabel("Taille du vocabulaire")
plt.title("Loi de Heaps")
plt.legend()

sauver("6_heaps.png")



paires = list(
    read_trec(fichiers, max_docs=N_HEATMAP)
)

ids_docs = [p[0] for p in paires]

compteurs = [
    Counter(prep(p[1]))
    for p in paires
]

score_max = {}

for c in compteurs:
    for t, f in c.items():
        if t in idf_corpus:
            sc = f * idf_corpus[t]

            if sc > score_max.get(t, 0):
                score_max[t] = sc

termes_h = sorted(
    score_max,
    key=score_max.get,
    reverse=True
)[:N_TERMES_HEATMAP]

if termes_h:
    matrice = np.array([
        [
            c.get(t, 0) * idf_corpus[t]
            for t in termes_h
        ]
        for c in compteurs
    ])

    plt.figure(figsize=(10, 5))

    sns.heatmap(
        matrice,
        xticklabels=termes_h,
        yticklabels=ids_docs,
        cmap="viridis"
    )

    plt.ylabel("Documents")

    plt.title(
        f"TF-IDF : {len(paires)} documents, "
        f"{len(termes_h)} termes"
    )

    sauver("7_heatmap_tfidf.png")


textes = [
    t
    for _, t in read_trec(fichiers, max_docs=N_TFIDF)
]

if textes:
    vec = TfidfVectorizer(
        tokenizer=prep,
        lowercase=False,
        token_pattern=None
    )

    X = vec.fit_transform(textes)

    densite = X.nnz / (
        X.shape[0] * X.shape[1]
    )

    print("\n===== MATRICE TF-IDF =====")

    print(
        f"Documents : {X.shape[0]}"
    )

    print(
        f"Termes : {X.shape[1]}"
    )

    print(
        f"Valeurs non nulles : {X.nnz}"
    )

    print(
        f"Densité : {densite:.4%}"
    )

    sp.save_npz(
        os.path.join(FIGURES, "tfidf_sous_ensemble.npz"),
        X
    )


print("\nTous les calculs sont terminés.")
print("Les statistiques et les graphiques sont dans :", FIGURES)
