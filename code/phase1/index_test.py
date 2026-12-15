import glob
import pyterrier as pt
from stats import read_trec
from preprocessing import _STOPWORDS

CORPUS_GLOB = r"D:\projet_ri\data\LongEval Train Collection\LongEval Train Collection\2023_01\French\Documents\Trec\*.txt"
fichiers = sorted(glob.glob(CORPUS_GLOB))


def docs(max_docs=None):
    for docno, texte in read_trec(fichiers, max_docs=max_docs):
        yield {"docno": docno, "text": texte}


indexer = pt.IterDictIndexer(
    r"D:\projet_ri\index_test",
    meta={"docno": 20},
    tokeniser="UTFTokeniser",
    stopwords=sorted(_STOPWORDS),
    stemmer="FrenchSnowballStemmer",
)
indexref = indexer.index(docs(max_docs=200))

index = pt.IndexFactory.of(indexref)
print(index.getCollectionStatistics().toString())

# Les identifiants sont-ils bien conservés ?
meta = index.getMetaIndex()
print("Premier docno dans l'index :", meta.getItem("docno", 0))
print("Premier docno dans le fichier :", next(docs(max_docs=1))["docno"])