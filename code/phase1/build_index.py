import argparse
import glob
import platform
import time

import pyterrier as pt
from stats import read_trec
from preprocessing import _STOPWORDS

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"
SEULS = set("abcdefghijklmnopqrstuvwxyz0123456789")
TOKENISEUR = "UTFTokeniser"
STEMMER = "FrenchSnowballStemmer"


def docs(fichiers, max_docs):
    for docno, texte in read_trec(fichiers, max_docs=max_docs):
        yield {"docno": docno, "text": texte}


parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True, help="dossier de l'index (doit ne pas exister)")
parser.add_argument("--max-docs", type=int, default=None, help="limiter le nombre de documents (test)")
args = parser.parse_args()

fichiers = sorted(glob.glob(CORPUS_GLOB))
stopwords = sorted(_STOPWORDS | SEULS)

indexer = pt.IterDictIndexer(
    args.out,
    meta={"docno": 20},
    tokeniser=TOKENISEUR,
    stopwords=stopwords,
    stemmer=STEMMER,
)

debut = time.perf_counter()
indexref = indexer.index(docs(fichiers, args.max_docs))
duree = time.perf_counter() - debut

index = pt.IndexFactory.of(indexref)
stats = index.getCollectionStatistics().toString()

rapport = (
    f"Dossier : {args.out}\n"
    f"Documents demandés : {args.max_docs or 'tous'}\n"
    f"Durée : {duree:.1f} s ({duree / 60:.1f} min)\n"
    f"Tokeniseur : {TOKENISEUR} | Stemmer : {STEMMER} | Mots vides : {len(stopwords)}\n"
    f"Python {platform.python_version()} | PyTerrier {pt.__version__}\n\n"
    f"{stats}\n"
)
print(rapport)
with open(args.out + "_stats.txt", "w", encoding="utf-8") as f:
    f.write(rapport)