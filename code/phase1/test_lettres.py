import pyterrier as pt
from preprocessing import _STOPWORDS, preprocess_text

SEULS = set("abcdefghijklmnopqrstuvwxyz0123456789")
stopwords = sorted(_STOPWORDS | SEULS)

phrase = "L'avocat mange 3 oranges et 15 poires, c'est s 1 j"

indexer = pt.IterDictIndexer(
    r"D:\projet_ri\index_mini3",
    meta={"docno": 20},
    tokeniser="UTFTokeniser",
    stopwords=stopwords,
    stemmer="FrenchSnowballStemmer",
)
indexref = indexer.index([{"docno": "d1", "text": phrase}])
index = pt.IndexFactory.of(indexref)

print("TERRIER :", sorted(kv.getKey() for kv in index.getLexicon()))
print("PYTHON  :", sorted(preprocess_text(phrase)))