import pyterrier as pt
from preprocessing import _STOPWORDS, preprocess_text

phrase = "Aujourd'hui l'avocat vend 12000 oranges pour 93270 euros, 1801a6 km² ."

indexer = pt.IterDictIndexer(
    r"D:\projet_ri\index_mini",
    meta={"docno": 20},
    tokeniser="UTFTokeniser",
    stopwords=sorted(_STOPWORDS),
    stemmer="FrenchSnowballStemmer",
)
indexref = indexer.index([{"docno": "d1", "text": phrase}])
index = pt.IndexFactory.of(indexref)

print("TERRIER :", sorted(kv.getKey() for kv in index.getLexicon()))
print("PYTHON  :", sorted(preprocess_text(phrase)))